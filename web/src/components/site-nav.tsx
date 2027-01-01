"use client";
import { useState } from "react";
import { ThemeToggle } from "./theme-toggle";
import { Brand, Sections, Btn, Menu } from "./edition/controls";
import "./edition/edition.css";

export function SiteNav() {
  const [menu, show] = useState(false);
  return (
    <div className="edition toolsHeader">
      <div className="annual">
        <div className="wrap editorialHeader">
          <header className="line">
            <Brand />
            <Sections />
            <ThemeToggle />
            <Btn name="menu" label="Explore" onClick={() => show(true)} />
          </header>
        </div>
        {menu && <Menu method={false} close={() => show(false)} />}
      </div>
    </div>
  );
}
