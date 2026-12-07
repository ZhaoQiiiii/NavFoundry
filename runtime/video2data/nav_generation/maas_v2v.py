"""Motion Lab 的视频增强适配器；登录信息和 Cookie 只保存在内存。

这是当前网页实际使用的 /api/enhance 接口，不把它冒充任意 R2V 模型。
证书由调用方明确提供，不全局关闭 TLS 校验；下载只允许同一服务地址。
"""
from __future__ import annotations

import http.cookiejar
import json
import ssl
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


class MaasError(RuntimeError):
    def __init__(self, status: int, detail: str):
        self.status = status
        super().__init__(f"MaaS HTTP {status}: {detail[:500]}")


def validate_seed(seed):
    """生成入口统一采用32位种子，避免推理链中的随机数实现发生越界。"""
    if type(seed) is not int or not 0 <= seed <= 2**32-1:
        raise ValueError('seed_must_be_uint32')


def reference_parameter_adjustments(requested, actual):
    """已实测 Pro5000 在24fps把361帧规整为362帧；其他变化仍拒绝。

    保留请求值，不能把服务端规整后的参数写回原始计划。
    """
    changes = {}
    for key, value in requested.items():
        if actual.get(key) == value:
            continue
        if (key == 'num_frames' and value == 361 and actual.get(key) == 362
                and requested.get('model') == 'minimax-h3-pro5000-1-dynamic'
                and requested.get('fps') == 24):
            changes[key] = {'requested':361, 'actual':362,
                            'reason':'Pro5000服务帧数规整，增加1帧；原请求保留'}
        else:
            raise RuntimeError('returned_reference_parameter_mismatch:' + key)
    return changes


class MotionLab:
    check_seed = staticmethod(validate_seed)

    def __init__(self, origin, login_origin, preview_port, ca_file, username, password):
        self.origin = origin.rstrip('/')
        self.login_origin = login_origin.rstrip('/')
        self.preview_port = int(preview_port)
        self._username, self._password = username, password
        self.jar = http.cookiejar.CookieJar()
        context = ssl.create_default_context(cafile=str(ca_file))
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self.jar),
            urllib.request.HTTPSHandler(context=context))

    def _url(self, route):
        url = urllib.parse.urljoin(self.origin + '/', route)
        expected = urllib.parse.urlsplit(self.origin)
        actual = urllib.parse.urlsplit(url)
        if (actual.scheme, actual.netloc) != (expected.scheme, expected.netloc):
            raise ValueError('cross_origin_media_or_api_not_allowed')
        return url

    def _open(self, request, timeout=60):
        try:
            return self.opener.open(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read(10000).decode('utf-8', errors='replace')
            try:
                obj = json.loads(body)
                detail = str(obj.get('error') or obj.get('detail') or 'request rejected')
            except (ValueError, AttributeError):
                detail = 'request rejected; non-JSON response'
            for secret in (self._username, self._password):
                if secret:
                    detail = detail.replace(secret, '[REDACTED]')
            raise MaasError(exc.code, detail) from None

    def login(self):
        data = urllib.parse.urlencode({'username': self._username, 'password': self._password}).encode()
        req = urllib.request.Request(self.login_origin + '/_auth/login', data=data, method='POST')
        with self._open(req) as response:
            response.read()
            if urllib.parse.urlsplit(response.geturl()).path != '/_workspace':
                raise RuntimeError('login_did_not_reach_workspace')
        with self._open(self._url('/?port=' + str(self.preview_port))) as response:
            page = response.read()
            if b'Motion Lab' not in page:
                raise RuntimeError('unexpected_preview_application')

    def json(self, route, data=None, timeout=60):
        body = None if data is None else json.dumps(data, ensure_ascii=False).encode()
        headers = {} if body is None else {'Content-Type': 'application/json'}
        req = urllib.request.Request(self._url(route), data=body, headers=headers,
                                     method='GET' if data is None else 'POST')
        with self._open(req, timeout=timeout) as response:
            return json.load(response)

    def upload_video(self, path):
        path = Path(path)
        if path.stat().st_size > 256 * 1024**2:
            raise ValueError('reference_video_exceeds_256MiB')
        req = urllib.request.Request(self._url('/api/uploads?kind=video'),
            data=path.read_bytes(), headers={'Content-Type': 'video/mp4'}, method='POST')
        with self._open(req, timeout=180) as response:
            result = json.load(response)
        if not result.get('id'):
            raise RuntimeError('upload_returned_no_asset_id')
        return result

    def enhance(self, input_asset, prompt, width, height, fps, seed):
        # The web application fixes regeneration to three steps. No guessed
        # strength/model/trajectory controls are sent to an undocumented API.
        self.check_seed(seed)
        return self.json('/api/enhance', {
            'source_upload': input_asset, 'prompt': prompt,
            'width': int(width), 'height': int(height),
            'fps': int(fps), 'seed': int(seed)}, timeout=180)

    def upload_image(self, path):
        """单张 PNG 首帧；该入口使用 i2av，不能把它写成首帧编辑。"""
        path = Path(path)
        if path.stat().st_size > 20 * 1024**2:
            raise ValueError('conditioning_image_exceeds_20MiB')
        payload = path.read_bytes()
        if not payload.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('conditioning_image_must_be_png')
        request = urllib.request.Request(self._url('/api/uploads?kind=image'),
            data=payload, headers={'Content-Type': 'image/png'}, method='POST')
        with self._open(request, timeout=180) as response:
            result = json.load(response)
        if not result.get('id'):
            raise RuntimeError('image_upload_returned_no_asset_id')
        return result

    def generate_image(self, input_asset, prompt, width, height, fps, seed, model, num_frames, steps):
        """使用实际 H3 单图生成路由，显式传模型和帧数，不走 Regenerate。"""
        self.check_seed(seed)
        return self.json('/api/generate-image', {
            'input_assets': [input_asset], 'prompt': prompt, 'model': model,
            'width': int(width), 'height': int(height), 'fps': int(fps),
            'seed': int(seed), 'num_frames': int(num_frames), 'steps': int(steps)}, timeout=180)

    def generate_references(self, input_assets, **parameters):
        """两张以上普通场景参考图交给 H3 ref2av；输出为视频，并非图片编辑接口。"""
        if not 2 <= len(input_assets) <= 9:
            raise ValueError('reference_generation_requires_2_to_9_images')
        self.check_seed(parameters['seed'])
        return self.json('/api/generate-image', {**parameters, 'input_assets': list(input_assets)}, timeout=180)

    def generate_text(self, **parameters):
        """按实际网页的文生视频入口生成底片，不经过外部图像生成工具。"""
        self.check_seed(parameters['seed'])
        return self.json('/api/generate', parameters, timeout=180)

    def job(self, job_id):
        jobs = self.json('/api/jobs')
        matches = [job for job in jobs if job.get('id') == job_id]
        if len(matches) != 1:
            raise RuntimeError('submitted_job_not_found_do_not_resubmit')
        return matches[0]

    def download(self, route, path):
        path = Path(path)
        temporary = path.with_suffix(path.suffix + '.download')
        with self._open(self._url(route), timeout=180) as response, temporary.open('wb') as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        temporary.replace(path)
