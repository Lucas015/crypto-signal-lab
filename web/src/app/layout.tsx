import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "crypto-signal-lab",
  description:
    "Leakage-free evaluation of crypto trading signals — purged walk-forward, cost-aware backtests, and live indicators.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
