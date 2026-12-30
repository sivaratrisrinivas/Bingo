import type { NextConfig } from "next";

// In local development the Python functions run separately, for example:
//   uv run python -m api.dev_server
// On Vercel, api/search.py and api/feedback.py are deployed as Python functions.
const pythonOrigin = process.env.BINGO_PYTHON_ORIGIN;

const nextConfig: NextConfig = {
  async rewrites() {
    if (!pythonOrigin) return [];
    return [
      { source: "/api/search", destination: `${pythonOrigin}/api/search` },
      { source: "/api/feedback", destination: `${pythonOrigin}/api/feedback` },
    ];
  },
};

export default nextConfig;
