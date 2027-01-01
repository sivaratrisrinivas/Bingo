import type { NextConfig } from "next";

// In local development the Python functions run separately, for example:
//   uv run python -m api.dev_server
// On Vercel, vercel.json routes both paths to the Python service in api/wsgi.py.
const pythonOrigin = process.env.BINGO_PYTHON_ORIGIN;

const nextConfig: NextConfig = {
  async rewrites() {
    if (!pythonOrigin) return [];
    return [
      { source: "/api/search", destination: `${pythonOrigin}/api/search` },
      { source: "/api/explain", destination: `${pythonOrigin}/api/explain` },
      { source: "/api/feedback", destination: `${pythonOrigin}/api/feedback` },
    ];
  },
};

export default nextConfig;
