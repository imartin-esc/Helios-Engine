# Builds the example gallery with Vite, then serves the static files with Caddy.
# The server never renders anything: WebGPU runs on each visitor's own GPU.
# Used on the Raspberry Pi behind the experiments hub (see docker-compose.yml).
FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
COPY packages/helios/package.json packages/helios/
RUN npm ci
COPY . .
# examples/ as the root and relative paths, so the gallery works under any URL prefix.
RUN npx vite build examples --config vite.config.ts --base ./ --outDir /site --emptyOutDir

FROM caddy:2-alpine
COPY deploy/Caddyfile /etc/caddy/Caddyfile
COPY --from=build /site /srv
RUN caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
EXPOSE 80
HEALTHCHECK --interval=60s --timeout=5s --start-period=10s \
    CMD wget -qO- http://127.0.0.1/ >/dev/null || exit 1
