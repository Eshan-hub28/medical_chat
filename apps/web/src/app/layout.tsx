import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DocPedia — Doctor-Only Clinical Reference",
  description:
    "Advisory-only clinical reference workspace for licensed medical professionals.",
  icons: {
    icon: "/favicon.svg",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
