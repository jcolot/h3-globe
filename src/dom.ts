type Child = Node | string;

/** A small element builder: properties, or attributes for names with a dash, then children. */
export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Record<string, unknown> = {},
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.includes("-")) el.setAttribute(k, String(v));
    else (el as unknown as Record<string, unknown>)[k] = v;
  }
  el.append(...children);
  return el;
}

export function iconButton(icon: string, label: string, onclick: () => void, disabled = false): HTMLButtonElement {
  return h("button", { type: "button", className: "h3-globe-btn", title: label, "aria-label": label, onclick, disabled }, icon);
}

export function link(href: string, text: string): HTMLAnchorElement {
  return h("a", { href, target: "_blank", rel: "noreferrer" }, text);
}
