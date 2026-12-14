# Separate verifier image: same pinned toolchain base image as environment/Dockerfile,
# with /tests baked in so Harbor pairs it with tests/docker-compose.yaml (verifier-only mounts
# such as /data/hidden_fixtures that are never mounted in the agent container).
FROM ghcr.io/a-suozhang/ultraspeed-bench-modal@sha256:e07716c8dfc04bcb29fec2d6688c61fd1d94030d9f238a9eba799cd479af8982
COPY . /tests/
RUN mkdir -p /task && ln -sf /opt/nsight-systems/bin/nsys /usr/local/bin/nsys
ENV PATH=/opt/harness/bin:${PATH}
WORKDIR /task
