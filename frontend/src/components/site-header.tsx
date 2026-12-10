"use client";

import { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, BarChart3, ChevronDown, Clock3, Columns2, Home, Image, Info, Layers3, Menu, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { BrandMark } from "@/components/brand";

const links = [
  { href: "/", label: "Home", icon: Home },
  { href: "/enhance", label: "Enhance", icon: Image },
  { href: "/comparison", label: "Comparison", icon: Columns2 },
  { href: "/analysis", label: "Analysis", icon: BarChart3 },
  { href: "/models", label: "Models", icon: Layers3 },
  { href: "/history", label: "History", icon: Clock3 },
  { href: "/system", label: "System", icon: Activity },
  { href: "/about", label: "About", icon: Info },
];

export function SiteHeader() {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);
  return (
    <header className="site-header">
      <div className="site-header__inner">
        <BrandMark />
        <nav className="top-nav" aria-label="Main navigation">
          {links.map(({ href, label, icon: Icon }) => {
            const active = pathname === href || (href !== "/" && pathname.startsWith(href));
            return (
              <Link key={href} href={href} className={`top-nav__link${active ? " is-active" : ""}`} aria-label={label} aria-current={active ? "page" : undefined}>
                <Icon size={18} strokeWidth={2.1} />
                <span>{label}</span>
              </Link>
            );
          })}
        </nav>
        <button className="mobile-menu-button" type="button" aria-label={open ? "Close navigation" : "Open navigation"} aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? <X size={22} /> : <Menu size={22} />}
        </button>
        <span className="nav-end-mark" aria-hidden="true"><ChevronDown size={16} /></span>
      </div>
      <AnimatePresence>
        {open && (
          <motion.nav className="mobile-nav" aria-label="Mobile navigation" initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }}>
            {links.map(({ href, label, icon: Icon }) => (
              <Link key={href} href={href} onClick={() => setOpen(false)} className={pathname === href ? "is-active" : ""}>
                <Icon size={19} />{label}
              </Link>
            ))}
          </motion.nav>
        )}
      </AnimatePresence>
    </header>
  );
}
