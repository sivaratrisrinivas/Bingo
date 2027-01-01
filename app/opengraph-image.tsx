import { ImageResponse } from "next/og";

export const size = {
  width: 1200,
  height: 630,
};

export const contentType = "image/png";

export default function OpenGraphImage() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          backgroundColor: "#f7f4ee",
          color: "#1d1b18",
          padding: "64px 72px",
          fontFamily: "Georgia, serif",
        }}
      >
        <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
          <div style={{ fontSize: "76px", fontWeight: 700, letterSpacing: "-0.02em" }}>Bingo</div>
          <div style={{ fontSize: "34px", color: "#5d574e" }}>
            Find the movie you half remember.
          </div>
        </div>

        <div
          style={{
            display: "flex",
            flexDirection: "column",
            gap: "12px",
            backgroundColor: "#ffffff",
            border: "2px solid #e2dcd0",
            borderRadius: "20px",
            padding: "28px 32px",
          }}
        >
          <div style={{ fontSize: "20px", color: "#8a3b12", fontWeight: 700 }}>
            Describe a scene, character, or vague memory
          </div>
          <div style={{ fontSize: "28px", color: "#1d1b18", lineHeight: 1.4 }}>
            &ldquo;a man wakes up in a hotel and has notes written on his body because he cannot make new memories&rdquo;
          </div>
        </div>

        <div style={{ fontSize: "22px", color: "#5d574e" }}>
          Free search across 5,000 global and Indian films. No login required.
        </div>
      </div>
    ),
    { ...size },
  );
}
