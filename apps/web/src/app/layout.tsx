import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DocPedia — Doctor-Only Clinical Decision Support",
  description:
    "Advisory-only clinical reference and decision-support workspace for licensed medical professionals.",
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
