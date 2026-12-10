FROM anyscale/ray:2.60.1-py312-cu130

RUN sudo apt-get update -y && sudo apt-get install -y wget kmod libxml2 build-essential libnuma-dev

# The base image's libfabric can report same-host GPU copies complete too early (#2850).
ARG SKYRL_EFA_INSTALLER_VERSION=1.52.0
ARG SKYRL_EFA_INSTALLER_SHA256=e44af72a7916c0f2820393985d45ce9f791598a37c3b19d0dcdea7a22981b569
ARG SKYRL_LIBFABRIC_VERSION=2.7.0amzn4.0
# Disable NGC auto-detection to upgrade the Ray base's standard libnccl-ofi package in place.
RUN efa_dir="$(mktemp -d)" \
    && archive="$efa_dir/aws-efa-installer.tar.gz" \
    && curl -fsSL --retry 3 "https://efa-installer.amazonaws.com/aws-efa-installer-${SKYRL_EFA_INSTALLER_VERSION}.tar.gz" -o "$archive" \
    && echo "$SKYRL_EFA_INSTALLER_SHA256  $archive" | sha256sum -c - \
    && tar -xzf "$archive" -C "$efa_dir" \
    && (cd "$efa_dir/aws-efa-installer" \
        && sudo ./efa_installer.sh -y --skip-kmod --skip-limit-conf --no-verify --disable-ngc) \
    && version="$(/opt/amazon/efa/bin/fi_info --version)" \
    && echo "$version" \
    && echo "$version" | grep -Fxq "libfabric: $SKYRL_LIBFABRIC_VERSION" \
    && sudo apt-get clean \
    && sudo rm -rf "$efa_dir" /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/0.9.4/install.sh | sh
# The uv installer writes to ~/.local/bin, which this base (unlike the slim images)
# leaves off PATH. Without this, `uv` is not found either by the build steps below or
# by the CI entrypoints at runtime.
ENV PATH=/home/ray/.local/bin:${PATH}
RUN echo "export RAY_RUNTIME_ENV_HOOK=ray._private.runtime_env.uv_runtime_env_hook.hook" >> /home/ray/.bashrc

RUN sudo apt-get update \
    && sudo apt-get install -y openssh-server iputils-ping net-tools iproute2 traceroute netcat \
    libopenexr-dev libxi-dev libglfw3-dev libglew-dev libomp-dev libxinerama-dev libxcursor-dev tzdata \
    && sudo apt-get clean && sudo rm -rf /var/lib/apt/lists/*

RUN sudo apt update && sudo apt install --fix-broken && sudo apt install -y default-jre-headless openjdk-8-jdk \
    && sudo apt-get clean \
    && sudo rm -rf /var/lib/apt/lists/*
