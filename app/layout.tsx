import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "手の運動トレーニング",
  description: "Webカメラと手の形で進める、子供と高齢者向けの手の運動アプリ",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="ja">
      <body>{children}</body>
    </html>
  );
}
