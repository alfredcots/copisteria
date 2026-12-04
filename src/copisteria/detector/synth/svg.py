"""Every group of a Verovio SVG rendered with svgBoundingBoxes: class, id, own box (PNG pixels), the element itself and
its ancestry, so a labeler can turn them into detector labels."""
import re
import xml.etree.ElementTree as ET

SVG = "{http://www.w3.org/2000/svg}"
XL = "{http://www.w3.org/1999/xlink}href"


class Page:
    def __init__(self, svg: str, png_width: int):
        self.root = ET.fromstring(svg)
        inner = self.root.find(f"{SVG}svg")
        vb = [float(v) for v in inner.get("viewBox").split()]
        margin = next(g for g in self.root.iter(f"{SVG}g") if g.get("class") == "page-margin")
        self.tx, self.ty = (float(v) for v in re.findall(r"[-\d.]+", margin.get("transform"))[:2])
        self.s = png_width / vb[2]
        self.parent = {c: p for p in self.root.iter() for c in p}
        self.sp_units = 180.0                      # Verovio's staff space in SVG units at unit 9 (MEI units x 10 x 2)

    @property
    def sp(self) -> float:
        return self.sp_units * self.s

    def px(self, b):
        return [(b[0] + self.tx) * self.s, (b[1] + self.ty) * self.s, (b[2] + self.tx) * self.s, (b[3] + self.ty) * self.s]

    def box(self, g):
        """The group's own bounding box (its 'X bounding-box' child rect), PNG pixels; None when it has none."""
        for c in g:
            if c.tag == f"{SVG}g" and "bounding-box" in (c.get("class") or "").split():
                r = c.find(f"{SVG}rect")
                if r is not None and float(r.get("width")) > 0 and float(r.get("height")) > 0:
                    x, y, w, h = (float(r.get(k)) for k in ("x", "y", "width", "height"))
                    return self.px([x, y, x + w, y + h])
        return None

    def groups(self, cls: str | None = None):
        for g in self.root.iter(f"{SVG}g"):
            c = (g.get("class") or "").split()
            if not c or "bounding-box" in c:
                continue
            if cls is None or c[0] == cls:
                yield g

    def ancestor(self, g, cls: str):
        p = self.parent.get(g)
        while p is not None:
            if (p.get("class") or "").split()[:1] == [cls]:
                return p
            p = self.parent.get(p)
        return None

    def ink_extent(self, g):
        """Union of the drawn paths / polygons / rects directly in ``g`` (not in child groups), SVG units, or None."""
        xs, ys = [], []
        for c in g:
            tag = c.tag[len(SVG):]
            if tag == "path":
                v = [float(t) for t in re.findall(r"-?[\d.]+", c.get("d", ""))]
                xs += v[0::2]; ys += v[1::2]
            elif tag == "polygon":
                v = [float(t) for t in re.findall(r"-?[\d.]+", c.get("points", ""))]
                xs += v[0::2]; ys += v[1::2]
            elif tag == "rect" and "bounding-box" not in (self.parent[c].get("class") or ""):
                x, y, w, h = (float(c.get(k, 0)) for k in ("x", "y", "width", "height"))
                xs += [x, x + w]; ys += [y, y + h]
        if not xs:
            return None
        return [min(xs), min(ys), max(xs), max(ys)]

    def staff_lines(self, staff_g):
        """y (SVG units) of the staff's five lines and their x span, from its direct path children."""
        ys, x0, x1 = [], None, None
        for c in staff_g:
            if c.tag == f"{SVG}path":
                v = [float(t) for t in re.findall(r"-?[\d.]+", c.get("d", ""))]
                if len(v) >= 4 and abs(v[1] - v[3]) < 1e-6:
                    ys.append(v[1]); x0 = v[0] if x0 is None else min(x0, v[0]); x1 = v[2] if x1 is None else max(x1, v[2])
        return sorted(ys), x0, x1
