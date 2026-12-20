# Strata (https://github.com/Niko1221/Strata) - thin wrapper around the prebuilt
# upstream image for darc-el-strata-backend in compose.yml.
#
# STRATA_VERSION is the single pin. Upstream image tags follow `<X.Y.Z>-<variant>`;
# see README.md ("Bumping Strata") before changing it.
ARG STRATA_VERSION=0.2.35
# cuda13 is the variant this project runs; the service in compose.yml states it too.
ARG STRATA_VARIANT=cuda13
FROM ghcr.io/niko1221/strata:${STRATA_VERSION}-${STRATA_VARIANT}

# The upstream image's HEALTHCHECK (GET /v1/models with the key) is inherited.
EXPOSE 8080
