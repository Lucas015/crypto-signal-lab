import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // The dashboard talks to the API directly from the browser (CORS is configured
  // on the FastAPI side), so no rewrites are needed. If you deploy the two behind
  // one origin, proxy /api and /ws here instead and drop NEXT_PUBLIC_API_BASE.
};

export default nextConfig;
