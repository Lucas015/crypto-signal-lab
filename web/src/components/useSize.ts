"use client";

import { useEffect, useRef, useState } from "react";

/**
 * Track an element's content width.
 *
 * Charts render in real pixels rather than a scaled `viewBox`, because scaling a
 * viewBox also scales stroke widths and text — a 2px line becomes 1.4px on a narrow
 * screen and 3px on a wide one. Measuring instead keeps every mark at its specified
 * weight at every size.
 */
export function useSize<T extends HTMLElement>() {
  const ref = useRef<T | null>(null);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const element = ref.current;
    if (!element) return;

    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry) setWidth(entry.contentRect.width);
    });
    observer.observe(element);
    setWidth(element.getBoundingClientRect().width);

    return () => observer.disconnect();
  }, []);

  return { ref, width };
}
