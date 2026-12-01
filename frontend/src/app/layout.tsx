import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import type { ReactNode } from "react";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
  display: "swap",
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "CIRYN-1 — Local AI Studio",
  description:
    "Interfaz conversacional 100% local para CIRYN-1, modelo de lenguaje bilingüe entrenado desde cero en CPU.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: ReactNode;
}>) {
  return (
    <html
      lang="es"
      data-theme="dark"
      className={`${geistSans.variable} ${geistMono.variable}`}
      suppressHydrationWarning
    >
      <body className="min-h-[100dvh] overflow-x-hidden antialiased selection:bg-[var(--accent-soft)] selection:text-[var(--ink-primary)]">
        {children}
      </body>
    </html>
  );
}
