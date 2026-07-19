# Quadropolis test levels

Installed on 2026-07-18 from the Quadropolis static mirror at
<https://quadropolis.github.io/>, source revision
`a6390bbdf566fee844d53ea8aeac02a1b26bcfcf` of
`quadropolis/quadropolis.github.io`.

These maps are intentionally small and are useful for editor, import/export,
and selected-geometry AI-detail tests. All three were launched successfully with
the selection-aware Cube-Bauhaus release and then closed normally.

| Map | License stated by the Quadropolis entry | Installed files | SHA-256 of `.ogz` |
| --- | --- | --- | --- |
| `medieval-sp` | CC0 1.0 | `packages/base/medieval-sp.{ogz,jpg}` | `3D3655D5CEF90E9B535563EC8EF428ADE9B74EF75C695C3F2CDBB97184154A58` |
| `idyll` | CC BY 4.0 | `packages/base/idyll.{ogz,jpg,txt,wpt}` | `0EC919B2FE0F6854FFB0DB70ED5FDFC17EB3EE4322350B39F7AD23B3F8F454C3` |
| `sauerowalk` | CC BY | `packages/base/sauerowalk.{ogz,cfg,jpg,wpt}` and `packages/sauerowalk_readme.txt` | `CBFB80091F32E2DCC5B05A606363A385DFFFEC906775327DD6A723D748A9926B` |

Cached source archives and hashes are retained in
`.installer-cache/quadropolis-test-levels/`. The repository mirror was cloned
without a working checkout at `.installer-cache/quadropolis-mirror/`.

`sauerowalk.cfg` references several legacy e6/e7 and related texture paths that
are not part of the current compact local texture set. Cube-Bauhaus still starts
the map and falls back for unavailable images; install those texture packs only
if visual fidelity to the original Sauerbraten release becomes a priority.

## Batch 2 — installed 2026-07-19

Ten additional community maps, curated from the same pinned mirror revision
(`a6390bbdf566fee844d53ea8aeac02a1b26bcfcf` of
`quadropolis/quadropolis.github.io`; archives extracted from the mirror's
`files/` tree, so no network fetch was involved). Selection favoured highly
rated singleplayer/scenic maps with self-contained archives. Node URLs below
are mirror anchors; each anchor also links the original
`http://quadropolis.us/node/<id>` page.

All ten `.ogz` files were verified headlessly (no GUI launch) with the new
integration test `crates/cube-world/tests/parse_base_maps.rs`, which scans
`packages/base/*.ogz` and asserts `cube_world::load_ogz` succeeds for every
map. Result: 35/35 maps parse (25 pre-existing + these 10).

| Map | Author(s) | Node | License stated | Installed files | SHA-256 of archive |
| --- | --- | --- | --- | --- | --- |
| `votivkirche` (VotivChurch) | MisanthropX | [#2093](https://quadropolis.github.io/#2093) | CC BY-NC-SA | `packages/base/votivkirche.ogz` | `votiv.zip` `87DEA98C52C25A6E124F5AC6368A2219A6D729A27D49BC1D310E4670C066DA77` |
| `tempest` | MisanthropX & t-chen | [#2317](https://quadropolis.github.io/#2317) | CC BY | `packages/base/tempest.{ogz,cfg,jpg}`, `packages/{tech1soc,penguins,misanthropx}/…`, `packages/models/dcp/blade_y/fast/obj.cfg`, `packages/sounds/{soundsnap,soundtransit}/…` (25 files) | `tempest.zip` `B272439DE4399FA6F828DB922FC8303B87DFA895772EAAC7666BCF19853013F5` |
| `justice` (Pad of Justice) | Nieb & Geartrooper | [#2318](https://quadropolis.github.io/#2318) | Other License (unspecified) | `packages/base/justice.{ogz,cfg,jpg}`, `packages/models/{mapmodels/justice,vegetation}/…`, `packages/skyboxes/remus/…`, `packages/textures/nieb/…` (131 files) | `justice4.zip` `EB353A097674BD4D599E404E82FB1C76A503C7ECEC7E0C4DC7966612C65C9C0E` |
| `level9` | rocknrol | [#972](https://quadropolis.github.io/#972) | Other License (unspecified) | `packages/base/level9.{ogz,cfg,txt}`, `packages/rnr/eclipse_*.jpg` (skybox) | `level9.zip` `ED456788F7CF6ABF193667F9291FD14EEFB998EA1FBA8E477EA7621AD4C66999` |
| `cphills` | Cooper | [#3755](https://quadropolis.github.io/#3755) | CC BY | `packages/base/cphills.{ogz,jpg}` (archive stored files at zip root; installed into `packages/base/`) | `cphills.zip` `88D0C5FA0840E5D4DABF0451C51EB5716CE2D599A511991A88CE14F4DD4665DA` |
| `lost` | Redon | [#1936](https://quadropolis.github.io/#1936) | CC BY-NC-SA | `packages/base/lost.{ogz,cfg,jpg}`, `packages/redon/{smbpackage.cfg,red_sp1/…}`, `packages/icons/redon/…` (23 files) | `lost.zip` `57111E1B332C989B44228C3C55653C0CA66A2D2B9AE2040691A24BE1C56A096D` |
| `spaceshift` | Anonymous post (bundled assets credited to Q009) | [#1983](https://quadropolis.github.io/#1983) | CC BY | `packages/base/spaceshift.{ogz,cfg,jpg,wpt}`, `packages/Q009/…` (34 textures), `packages/sounds/Q009/ambience/…` | `speceshift_u7.zip` `79F71EB27CB14E7C395177B2DEF4DBBC23E55D5F556CCB79B6FFC5175AC6430E` |
| `kopenhagen` | Cooper | [#3423](https://quadropolis.github.io/#3423) | Copyright (all rights reserved per node category; map is included in official Sauerbraten releases) | `packages/base/kopenhagen.{ogz,jpg,wpt}` | `kopenhagen.zip` `34BF0A32B002B682C7C210A9A97190622645197197472A2FC152B2586B26CC9A` |
| `skrsp1` (SPMC: Meltdown v1.2) | Skur | [#3860](https://quadropolis.github.io/#3860) | CC BY-NC-SA | `packages/base/skrsp1.{ogz,cfg,jpg}` + `skrsp1_readme.txt`, `packages/skur/…`, `packages/models/mapmodels/{quakish,rpg}/…`, `packages/textures/yves_allaire/e7/…` (43 files) | `skrsp1_v1.2.zip` `05456B18A7E2B1FD72B1F3AD9E90D221649F6D8E8247B7244DBAAB7B742E6C21` |
| `fanatic_caves` (Caves) | Marc A. Pullen (Fanatic) | [#715](https://quadropolis.github.io/#715) | Other License (unspecified; bundled readme states no license) | `packages/base/fanatic_caves.{ogz,cfg,jpg,txt,ogg}` + screenshot, `packages/sounds/fanatic/…` (9 wavs) | `fanatic_caves.zip` `5B281BA75E8F42C507592E11574515ADA0650F1499E087BADC8C75698A79CCF1` |

Batch-2 caveats:

- No existing file was overwritten; every extracted path was new. Junk files
  (`Thumbs.db`) and a demo recording (`Obidos.dmo` in a rejected candidate)
  were not installed.
- `taj_mahal` (node #1094) was initially installed but its `taj_mahal.ogz`
  fails gzip checksum validation in `cube_world::load_ogz` ("corrupt gzip
  stream does not have a matching checksum"), so it was removed again and
  replaced by `fanatic_caves`.
- Legacy-texture fallback (same as `sauerowalk`): the compact checkout ships
  only `packages/base` and `packages/gk`, so stock-Sauerbraten texture dirs
  referenced by map cfgs are absent and fall back at load time. Specifically:
  `tempest` references `egyptsoc`, `ik2k`; `justice` references `ik2k`;
  `lost` references `lunaran`, `philipk`; `spaceshift` references
  `evil_textures`, `ik2k`, `lunaran`, `philipk`, `rorschach`; `skrsp1`
  references `dg`, `evil_textures`, `golgotha`, `gor`, `tomek`.
  `votivkirche`, `cphills`, and `kopenhagen` ship no cfg and use default
  texture slots; `level9` and `fanatic_caves` cfgs reference no texture files
  directly. Textures bundled inside each archive were installed and resolve.
- Singleplayer maps with monsters/scripts (`level9`, `lost`, `skrsp1`,
  `fanatic_caves`) rely on stock mapmodel/monster content for full fidelity;
  geometry parsing and editor use are unaffected.

Batch-2 archives are retained alongside the batch-1 ones in
`.installer-cache/quadropolis-test-levels/`.
