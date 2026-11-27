workflow = dict(
    name="format_convert_workflow",
    data=dict(
        # input_path="/manifold-obs/collect_data/ubt/sorting_clothes_v2/260804/204条通过ubt.jsonl", 
        input_path=[
            # "/manifold-obs/collect_data/ubt/sorting_clothes_v2/260726/episodes_2026-07-20_2026-07-26_20260726_211117.jsonl",
            # "/manifold-obs/collect_data/ubt/sorting_clothes_v2/260803/优必选217通过0803采.jsonl",
            # "/manifold-obs/collect_data/ubt/sorting_clothes_v2/260804/204条通过ubt.jsonl",  

            # "/manifold-obs/collect_data/ti5/sorting_clothes_v2/260725/episodes_2026-07-25_2026-07-25_20260727_165118.jsonl",
            # "/manifold-obs/collect_data/ti5/sorting_clothes_new_v2/260802/episodes_2026-08-02_2026-08-02_20260802_184455.jsonl"

            # "/manifold-obs/collect_data/cobot_magic/sort_product_1/260804/4快递.jsonl",
            # "/manifold-obs/collect_data/cobot_magic/sort_product_1/260805/5快递.jsonl",
            # "/manifold-obs/collect_data/cobot_magic/sort_product_1/260807/'7快递 (1).jsonl'",
            # "/manifold-obs/collect_data/cobot_magic/sort_product_1/260810/episodes_2026-08-10_2026-08-10_20260810_155053.jsonl"

            # "/manifold-obs/collect_data/ubt/sorting_clothes_new_v2/260807/248通过ubx.jsonl",
            # "/manifold-obs/collect_data/ubt/sorting_clothes_new_v2/260808/episodes_2026-08-08_2026-08-08_20260809_162004.jsonl",
            # "/manifold-obs/collect_data/ubt/sorting_clothes_new_v2/260809/9ubt.jsonl",

            "/manifold-obs/collect_data/ubt/pick_clothes_v1/260812/260812.jsonl",
            "/manifold-obs/collect_data/ubt/pick_clothes_v1/260813/260813.jsonl"
        ],
        output_path="/ML-vePFS/shared/world_action_model_data/self_collected/ubt",
    ),
    tasks=dict(
        # ---- 1) data filter (runs first): range-check source, mark validity ----
        data_filter=dict(
            type="DataFilterTask",
            runtime=dict(num_workers=10, device="cpu", workers_per_gpu=1, overwrite=False),
            ontology="ubt",   # ubt, ti5, umi, agilex
            data_range_tol=0.5,
        ),
        # ---- 2) format convert: source episode.hdf5 -> training hdf5 ----
        # Generic (no per-ontology config): copies the low-dim tree verbatim and
        # encodes each mp4 declared in /metadata/cameras into observations/camera/<cam>.
        format_convert=dict(
            type="FormatConvertTask",
            runtime=dict(num_workers=10, device="cpu", workers_per_gpu=1, overwrite=False),
            # Optional generic knobs (defaults shown): trim, max_extra_frames, jpeg_quality
            # trim="tail", max_extra_frames=1, jpeg_quality=95,
        ),
    ),
)
