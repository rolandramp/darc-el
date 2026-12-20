# Strata server

One Dockerfile builds `darc-el-strata-backend` (profile `strata`) in `compose.yml`.
It is a thin wrapper around the upstream `ghcr.io/niko1221/strata` image; the
service's `environment` (from `STRATA_*` in `.env`) picks the model and sizing.

| Service | Variant | Host port |
| --- | --- | --- |
| `darc-el-strata-backend` (profile `strata`) | `cuda13` | 1236 |

## Bumping Strata

The release is pinned by `ARG STRATA_VERSION` in `Dockerfile`. It is currently
`0.2.35`. The pin is in no other place.

1. Change `STRATA_VERSION` in `Dockerfile`. Upstream image tags follow
   `<X.Y.Z>-<variant>`, for example `0.2.35-cuda13`. Check that the tag exists:
   `docker manifest inspect ghcr.io/niko1221/strata:0.2.35-cuda13`.
2. Rebuild and restart:

   ```bash
   docker compose --profile strata build darc-el-strata-backend
   docker compose --profile strata up -d darc-el-strata-backend
   ```

The image tag and the engine version Strata reports (`GET /props` →
`build_info`, shown on the Monitor page) are numbered separately.

To try another release for one build without changing the pin:
`docker compose --profile strata build --build-arg STRATA_VERSION=X.Y.Z darc-el-strata-backend`.

## Build standalone

```bash
docker build -t darc-el-strata dockerimage/strata
```
