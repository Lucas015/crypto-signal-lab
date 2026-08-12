import type { NextConfig } from "next";

/**
 * Output mode, chosen by the thing doing the building.
 *
 * Three consumers want three different layouts, and hardcoding any one of them breaks
 * the other two:
 *
 * `standalone`
 *     A self-contained server plus only the node_modules actually reached. Set by
 *     `web/Dockerfile`, which needs it so the runtime image can skip `npm install`.
 *
 * `export`
 *     A directory of static files, for the published site that reads precomputed JSON
 *     and has no backend at all.
 *
 * unset
 *     Next's default. **This is what Vercel needs.** Vercel runs its own output
 *     tracing after the build, and `standalone` writes a different layout, so the
 *     trace step fails looking for `.next/next-server.js.nft.json`, a file standalone
 *     mode never produces. The error names a missing file rather than the setting that
 *     caused it, which makes it worth this comment.
 */
const requested = process.env.NEXT_OUTPUT;
const output =
  requested === "standalone" || requested === "export" ? requested : undefined;

const nextConfig: NextConfig = {
  reactStrictMode: true,
  ...(output ? { output } : {}),
  // Behind nginx the dashboard and the API share an origin, so the browser fetches
  // relative paths and needs no rewrites here. Set NEXT_PUBLIC_API_BASE for the
  // native dev loop, where the API is on a different port.
};

export default nextConfig;
