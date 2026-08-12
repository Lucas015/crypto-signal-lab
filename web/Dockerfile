# The dashboard image. Multi-stage so the runtime carries no toolchain.
#
# `builder` is also used directly by `make test-web` — see the web_ci service in
# docker-compose.yml. It is the only stage with devDependencies, so typecheck and
# lint have to run there.

# --- deps ----------------------------------------------------------------
FROM node:22-alpine AS deps
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci

# --- builder -------------------------------------------------------------
FROM node:22-alpine AS builder
WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .

# NEXT_PUBLIC_* values are inlined at build time, not read at runtime. Left empty
# on purpose: the dashboard is served same-origin behind nginx, so it fetches
# relative paths (/api, /ws) and needs no base URL. Setting one here would hardcode
# a hostname into the bundle.
ENV NEXT_PUBLIC_API_BASE=""
ENV NEXT_TELEMETRY_DISABLED=1
# Asked for explicitly rather than baked into next.config.ts, because Vercel needs the
# default output mode and fails its own trace step if standalone is forced on it.
ENV NEXT_OUTPUT=standalone
RUN npm run build

# --- runner --------------------------------------------------------------
FROM node:22-alpine AS runner
WORKDIR /app

ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0

# Do not run as root.
RUN addgroup -g 1001 -S nodejs && adduser -S nextjs -u 1001

# NEXT_OUTPUT=standalone above emits a minimal server plus only the node_modules the
# build actually reached, which is why no npm install happens in this stage.
COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./.next/static
COPY --from=builder --chown=nextjs:nodejs /app/public ./public

USER nextjs
EXPOSE 3000

CMD ["node", "server.js"]
