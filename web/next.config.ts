import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // Emits a self-contained server plus only the node_modules actually reached, so
  // the runtime image needs no npm install. Required by web/Dockerfile.
  output: "standalone",
  // Behind nginx the dashboard and the API share an origin, so the browser fetches
  // relative paths and needs no rewrites here. Set NEXT_PUBLIC_API_BASE for the
  // native dev loop, where the API is on a different port.
};

export default nextConfig;
