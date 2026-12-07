# Vendored dependencies

- Upstream collection source commit: `9a322284ca6493ea11f56338ef75c303a0e61fc5`
  plus the 6 uncommitted working-tree changes present on 2026-12-07
  (PLY input staging and `--cleanup`)
- SUPER: git submodule `https://github.com/ZhaoQiiiii/SUPER`, branch `foundry`,
  commit `7d97744cd9bb902867f8b4f54ba6f21a224e5ea0` (published from the copy of
  `runtime/common/SUPER` at the commit above)
- RoboKit: git submodule `https://github.com/ZhaoQiiiii/RoboKit`, branch `foundry`,
  commit `06777144fb28f227d2fff5cba2d4175042da6ff8` (published as the `foundry`
  snapshot from this copy)
- Copied: 2026-12-07
- SUPER and RoboKit are tracked as git submodules on their `foundry` branches.
  Update by advancing each submodule to a new `foundry` commit.
