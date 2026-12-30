import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Bingo: find the movie you half remember",
  description: "Describe a movie you half remember and Bingo suggests matches.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
