# Vendored dependencies

- Upstream collection source commit: `9a322284ca6493ea11f56338ef75c303a0e61fc5`
  plus the 6 uncommitted working-tree changes present on 2026-12-07
  (PLY input staging and `--cleanup`)
- SUPER: copied from `runtime/common/SUPER` at the same commit
- RoboKit: git submodule `https://github.com/ZhaoQiiiii/RoboKit`, branch `foundry`,
  commit `06777144fb28f227d2fff5cba2d4175042da6ff8` (published as the `foundry`
  snapshot from this copy)
- Copied: 2026-12-07
- SUPER is a plain source copy; RoboKit is tracked as a git submodule. Update by
  re-copying SUPER and advancing the RoboKit submodule to a new `foundry` commit.
