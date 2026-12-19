"""Add click-by-click fade-in animations to one slide: shapes named 'aNN_...' appear on click NN (in order)."""
import re
import sys
import zipfile
from collections import OrderedDict


def build_timing(groups):
    ids = iter(range(3, 100000))
    clicks = []
    for spids in groups:
        effects = []
        for k, sp in enumerate(spids):
            node = "clickEffect" if k == 0 else "withEffect"
            effects.append(
                f'<p:par><p:cTn id="{next(ids)}" presetID="10" presetClass="entr" presetSubtype="0" fill="hold" grpId="0" nodeType="{node}">'
                f'<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
                f'<p:set><p:cBhvr><p:cTn id="{next(ids)}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
                f'<p:tgtEl><p:spTgt spid="{sp}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst>'
                f'</p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set>'
                f'<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{next(ids)}" dur="400"/>'
                f'<p:tgtEl><p:spTgt spid="{sp}"/></p:tgtEl></p:cBhvr></p:animEffect>'
                f'</p:childTnLst></p:cTn></p:par>')
        outer, inner = next(ids), next(ids)
        clicks.append(
            f'<p:par><p:cTn id="{outer}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst><p:childTnLst>'
            f'<p:par><p:cTn id="{inner}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
            + "".join(effects) + '</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>')
    bld = "".join(f'<p:bldP spid="{sp}" grpId="0" animBg="1"/>' for g in groups for sp in g)
    return ('<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
            '<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
            + "".join(clicks) +
            '</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
            '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
            f'</p:childTnLst></p:cTn></p:par></p:tnLst><p:bldLst>{bld}</p:bldLst></p:timing>')


def main(path, slide_no):
    z = zipfile.ZipFile(path)
    items = {n: z.read(n) for n in z.namelist()}
    infos = {n: z.getinfo(n) for n in z.namelist()}
    z.close()
    name = f"ppt/slides/slide{slide_no}.xml"
    xml = items[name].decode("utf-8")
    groups = OrderedDict()
    for spid, nm in re.findall(r'<p:cNvPr id="(\d+)" name="(a\d\d)_[^"]*"', xml):
        groups.setdefault(nm, []).append(spid)
    order = [groups[k] for k in sorted(groups)]
    assert order, "no aNN_ shapes found"
    assert "<p:timing>" not in xml
    timing = build_timing(order)
    xml = xml.replace("</p:clrMapOvr>", "</p:clrMapOvr>" + timing, 1) if "</p:clrMapOvr>" in xml \
        else xml.replace("</p:sld>", timing + "</p:sld>")
    items[name] = xml.encode("utf-8")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as out:
        for n, data in items.items():
            out.writestr(infos[n], data)
    print(f"slide {slide_no}: {len(order)} clicks, {sum(map(len, order))} shapes")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
