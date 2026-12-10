# Vendored third-party source

Some of the dependencies of this project, have lab specific edits. Here we vendor a copy of the code for dependencies 
we edited within the lab. This ease installation of the tool, and comply with the dependencies license. 
Each directory carries the upstream licence and a `NOTICE` stating what was changed, as GPL
section 5(a) requires.

`repdna/` is imported directly and ships in the installed package.

| Directory | Upstream | Version | Why vendored | Changed here |
| --- | --- | --- | --- | --- |
| `repdna/` | `github.com/burstein-lab/repDNA`, commit `8dbee59` (branch `performance_work`) | 1.1.4 | Declared as a git URL, which a conda recipe cannot resolve | `doc/`, `example/` and `test/` dropped; the 34 absolute self-imports rewritten to relative form. No computation changed |
