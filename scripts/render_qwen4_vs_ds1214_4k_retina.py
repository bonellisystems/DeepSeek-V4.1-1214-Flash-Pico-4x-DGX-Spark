#!/usr/bin/env python3
"""Render the Bonelli Systems 4K Retina Comparison Card (1280x720 logical @ 3x = 3840x2160):
Qwen4-35B-A3B (Wave 25 Final, DP=4) vs DeepSeek-V4.1-Flash-1214 (Wave 5 5b4b673 / f02a091, 4x Ring) on 4x NVIDIA DGX Spark.
Exact 1-to-1 layout parity with the Mac Studio M5 Ultra comparison card."""
import os
import shutil
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parent.parent
HTML_PATH = REPO / "assets" / "qwen4-vs-ds1214-4x-spark-4k-retina.html"
PNG_PATH = REPO / "assets" / "qwen4-vs-ds1214-4x-spark-4k-retina.png"
ART_PATH = Path(os.environ["RETINA_ART_OUT"]) if os.environ.get("RETINA_ART_OUT") else None

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=1280, initial-scale=1.0" />
<title>Bonelli Systems — Qwen4-35B-A3B vs DeepSeek-V4.1-1214 (4× DGX Spark) 4K Retina Card</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700;800&display=swap" rel="stylesheet" />
<style>
  :root {
    --bg: #020812;
    --card: #07101E;
    --card-2: #0B1628;
    --gold: #E7CA70;
    --gold-bright: #F4DD94;
    --gold-dim: rgba(231, 202, 112, 0.32);
    --gold-soft: rgba(231, 202, 112, 0.10);
    --ice: #6EC1E2;
    --ice-bright: #99D9F2;
    --ice-dim: rgba(110, 193, 226, 0.32);
    --ice-soft: rgba(110, 193, 226, 0.10);
    --ink: #F4F6F9;
    --ink-2: #C2CEDE;
    --ink-3: #8394AB;
    --rule: rgba(255, 255, 255, 0.12);
    --rule-gold: rgba(231, 202, 112, 0.42);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  html, body {
    width: 1280px;
    height: 720px;
    overflow: hidden;
    background:
      radial-gradient(680px 340px at 14% 0%, rgba(110, 193, 226, 0.12), transparent 62%),
      radial-gradient(660px 340px at 86% 100%, rgba(231, 202, 112, 0.11), transparent 62%),
      var(--bg);
    color: var(--ink);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
  }

  .mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    font-variant-numeric: tabular-nums;
  }

  .wrap {
    width: 1280px;
    height: 720px;
    padding: 15px 20px 11px 20px;
    display: flex;
    flex-direction: column;
    gap: 9px;
  }

  /* HEADER */
  .hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding-bottom: 8px;
    border-bottom: 1.5px solid var(--rule-gold);
  }

  .hdr-l {
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
  }

  .brand-lockup {
    display: flex;
    align-items: center;
    gap: 9px;
    padding-right: 12px;
    border-right: 1px solid var(--rule);
    flex-shrink: 0;
  }

  .brand-txt {
    display: flex;
    flex-direction: column;
    line-height: 1;
  }
  .brand-name {
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 0.22em;
    color: var(--ink);
  }
  .brand-sub {
    font-size: 7.5px;
    font-weight: 700;
    letter-spacing: 0.34em;
    color: var(--gold);
    margin-top: 3px;
  }

  .title-block {
    display: flex;
    flex-direction: column;
    gap: 3px;
    min-width: 0;
  }

  .title-row {
    display: flex;
    align-items: center;
    gap: 9px;
  }

  .hdr-title {
    font-size: 19.5px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--ink);
    white-space: nowrap;
  }
  .hdr-title .i { color: var(--ice-bright); }
  .hdr-title .g { color: var(--gold); }
  .hdr-title .m { color: var(--ink-3); font-weight: 600; font-size: 15px; margin: 0 2px; }

  .eng-pill {
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.06em;
    padding: 3px 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--gold), var(--gold-bright));
    color: #020812;
    white-space: nowrap;
  }

  .hdr-sub {
    font-size: 10.2px;
    color: var(--ink-2);
    white-space: nowrap;
  }

  .hdr-pills {
    display: flex;
    gap: 7px;
    flex-shrink: 0;
  }

  .hpill {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-radius: 7px;
    padding: 4.5px 9px;
    text-align: right;
  }
  .hpill.gold { border-color: var(--gold-dim); background: rgba(231, 202, 112, 0.08); }
  .hpill.ice  { border-color: var(--ice-dim); background: rgba(110, 193, 226, 0.08); }

  .hpill-v {
    font-size: 11.5px;
    font-weight: 800;
    color: var(--ink);
    line-height: 1.15;
    white-space: nowrap;
  }
  .hpill.gold .hpill-v { color: var(--gold); }
  .hpill.ice  .hpill-v { color: var(--ice-bright); }
  .hpill-l {
    font-size: 8px;
    font-weight: 700;
    letter-spacing: 0.07em;
    color: var(--ink-3);
    margin-top: 2px;
    white-space: nowrap;
  }

  /* TOP 4 KPI STRIP */
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }

  .kpi {
    background: linear-gradient(180deg, rgba(11, 22, 40, 0.96), rgba(7, 16, 30, 0.96));
    border: 1px solid var(--rule);
    border-top: 2.5px solid var(--gold);
    border-radius: 9px;
    padding: 8px 11px 7px 11px;
    display: flex;
    flex-direction: column;
    gap: 3px;
    min-width: 0;
  }
  .kpi.ice { border-top-color: var(--ice); }

  .kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
  }

  .kpi-title {
    font-size: 9.5px;
    font-weight: 800;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--ink-2);
    white-space: nowrap;
  }

  .badge {
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.04em;
    padding: 2px 6.5px;
    border-radius: 5px;
    background: var(--gold-soft);
    border: 1px solid var(--gold-dim);
    color: var(--gold);
    white-space: nowrap;
  }
  .kpi.ice .badge {
    background: var(--ice-soft);
    border-color: var(--ice-dim);
    color: var(--ice-bright);
  }

  .kpi-val {
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.08;
    white-space: nowrap;
  }
  .v-ice  { color: var(--ice-bright); }
  .v-gold { color: var(--gold); }
  .v-vs   { font-size: 13px; font-weight: 600; color: var(--ink-3); margin: 0 3px; }
  .kpi-unit {
    font-size: 11px;
    font-weight: 700;
    color: var(--ink-2);
    letter-spacing: 0;
    margin-left: 4px;
  }

  .kpi-sub {
    font-size: 9.8px;
    color: var(--ink-2);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  /* 3-COLUMN BODY */
  .body-grid {
    flex: 1;
    display: grid;
    grid-template-columns: 1.06fr 1.15fr 0.96fr;
    gap: 11px;
    min-height: 0;
  }

  .panel {
    background: linear-gradient(180deg, rgba(8, 17, 32, 0.96), rgba(4, 11, 22, 0.98));
    border: 1px solid var(--rule);
    border-radius: 10px;
    padding: 10px 12px 9px 12px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 0;
    min-width: 0;
  }

  .panel-hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 5.5px;
    border-bottom: 1px solid var(--rule-gold);
    margin-bottom: 6px;
    gap: 6px;
  }

  .panel-title {
    font-size: 11.2px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink);
    display: flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
  }

  .dot-gold {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--gold); display: inline-block; flex-shrink: 0;
  }
  .dot-ice {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--ice); display: inline-block; flex-shrink: 0;
  }

  .panel-sub {
    font-size: 9.5px;
    font-weight: 600;
    color: var(--ink-3);
    white-space: nowrap;
  }

  /* COMPARISON TABLES (LEFT) */
  table.cmp {
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 5px;
  }
  table.cmp th {
    font-size: 8.5px;
    font-weight: 800;
    letter-spacing: 0.07em;
    color: var(--ink-3);
    text-transform: uppercase;
    text-align: right;
    padding: 0 4px 3.5px 4px;
    border-bottom: 1px solid var(--rule);
    white-space: nowrap;
  }
  table.cmp th:first-child { text-align: left; padding-left: 2px; }
  table.cmp th.ci { color: var(--ice-bright); }
  table.cmp th.cg { color: var(--gold); }
  table.cmp td {
    font-size: 10.6px;
    font-weight: 600;
    text-align: right;
    padding: 4.1px 4px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.055);
    color: var(--ink-2);
    white-space: nowrap;
  }
  table.cmp td:first-child { text-align: left; padding-left: 2px; color: var(--ink); font-weight: 700; }
  table.cmp td.ci { color: var(--ice-bright); font-weight: 800; }
  table.cmp td.cg { color: var(--gold); font-weight: 800; }
  table.cmp td.rat { font-size: 10px; font-weight: 800; color: var(--ink); }
  table.cmp tr.row-hi {
    background: rgba(110, 193, 226, 0.10);
  }
  table.cmp tr.row-hi td { color: var(--ink); }
  table.cmp tr.row-hi td.rat { color: var(--ice-bright); }
  table.cmp tr.row-hi-gold {
    background: rgba(231, 202, 112, 0.11);
  }
  table.cmp tr.row-hi-gold td { color: var(--ink); }
  table.cmp tr.row-hi-gold td.rat { color: var(--gold); }

  /* SUBSECTION LABELS */
  .sub-lbl {
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--gold);
    margin: 4px 0 4px 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .sub-lbl.ice { color: var(--ice-bright); }
  .sub-lbl span.mini { color: var(--ink-3); font-weight: 600; letter-spacing: 0.04em; text-transform: none; }

  /* SOLO C=1 DUAL 5-WORKLOADS */
  .solo-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 5px;
  }
  .solo-box {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 4.5px 3px;
    text-align: center;
  }
  .solo-k { font-size: 8.5px; font-weight: 800; letter-spacing: 0.05em; color: var(--ink-3); }
  .solo-i { font-size: 13.5px; font-weight: 800; color: var(--ice-bright); line-height: 1.15; margin-top: 2px; }
  .solo-g { font-size: 11px; font-weight: 700; color: var(--gold); line-height: 1.15; margin-top: 1px; }
  .solo-r { font-size: 8px; font-weight: 700; color: var(--ink-3); margin-top: 2px; }

  /* ROOFLINE STRIP (LEFT BOTTOM) */
  .roof-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 5.5px;
    margin-top: 5px;
  }
  .roof-box {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 4.5px 6px;
  }
  .roof-box.ice  { border-color: var(--ice-dim); }
  .roof-box.gold { border-color: var(--gold-dim); }
  .roof-k { font-size: 8px; font-weight: 800; letter-spacing: 0.07em; color: var(--ink-3); }
  .roof-v { font-size: 11.8px; font-weight: 800; color: var(--ink); margin-top: 1.5px; white-space: nowrap; }
  .roof-v .i { color: var(--ice-bright); }
  .roof-v .g { color: var(--gold); }
  .roof-s { font-size: 8.5px; color: var(--ink-2); margin-top: 1px; white-space: nowrap; }

  /* CENTER: PAIRED INTELLIGENCE BARS */
  .legend-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: var(--card-2);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 5px;
    padding: 3.5px 8px;
    margin-bottom: 5px;
    font-size: 9px;
    font-weight: 700;
    color: var(--ink-2);
  }
  .leg-item { display: flex; align-items: center; gap: 5px; white-space: nowrap; }
  .swatch-g { width: 12px; height: 5px; border-radius: 999px; background: linear-gradient(90deg, #C7A243, #F7E5A8); display: inline-block; }
  .swatch-i { width: 12px; height: 5px; border-radius: 999px; background: linear-gradient(90deg, #3B8FB5, #B4E6F9); display: inline-block; }

  .bars-wrap {
    display: flex;
    flex-direction: column;
    gap: 0;
    flex: 1;
    justify-content: space-between;
    padding: 4px 0 6px 0;
  }

  .dpbar {
    display: flex;
    flex-direction: column;
    gap: 2.5px;
  }
  .dpbar-hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 5px;
  }
  .dpbar-l {
    display: flex;
    align-items: center;
    gap: 5.5px;
    min-width: 0;
  }
  .dpbar-name {
    font-size: 11px;
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
  }
  .dtag {
    font-size: 8px;
    font-weight: 800;
    padding: 1px 5px;
    border-radius: 4px;
    background: var(--gold-soft);
    border: 1px solid var(--gold-dim);
    color: var(--gold);
    white-space: nowrap;
  }
  .dtag.tie {
    background: var(--ice-soft);
    border-color: var(--ice-dim);
    color: var(--ice-bright);
  }
  .dnote {
    font-size: 8.8px;
    color: var(--ink-3);
    white-space: nowrap;
  }
  .dpbar-r {
    display: flex;
    align-items: baseline;
    gap: 5px;
    flex-shrink: 0;
    white-space: nowrap;
  }
  .sc-g { font-size: 11.5px; font-weight: 800; color: var(--gold); }
  .sc-sep { font-size: 9px; color: var(--ink-3); }
  .sc-i { font-size: 11px; font-weight: 800; color: var(--ice-bright); }

  .dual-tracks {
    display: flex;
    flex-direction: column;
    gap: 2.5px;
  }
  .pbar-track {
    height: 5.5px;
    width: 100%;
    background: rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    overflow: hidden;
  }
  .pbar-fill-gold {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #C7A243, #E7CA70, #F7E5A8);
  }
  .pbar-fill-ice {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #3B8FB5, #6EC1E2, #B4E6F9);
  }

  /* FRONTIER v2 CALLOUT STRIP */
  .v2-strip {
    background: linear-gradient(90deg, rgba(231,202,112,0.12), rgba(110,193,226,0.09));
    border: 1px solid var(--gold-dim);
    border-radius: 6px;
    padding: 5.5px 8px;
    font-size: 9px;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.44;
    margin: 5px 0 6px 0;
    white-space: nowrap;
  }
  .v2-strip .vk { color: var(--gold); font-weight: 800; }
  .v2-strip .vi { color: var(--ice-bright); font-weight: 800; }

  /* MODE 4-TILE STRIP */
  .mode-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 5.5px;
  }
  .mode-box {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 5px 4px;
    text-align: center;
  }
  .mode-box.gold { border-color: var(--gold-dim); }
  .mode-box.ice  { border-color: var(--ice-dim); }
  .mode-k { font-size: 8px; font-weight: 800; letter-spacing: 0.05em; color: var(--ink-3); white-space: nowrap; }
  .mode-v { font-size: 13.5px; font-weight: 800; color: var(--gold); margin: 1.5px 0; white-space: nowrap; }
  .mode-box.ice .mode-v { color: var(--ice-bright); }
  .mode-s { font-size: 8px; color: var(--ink-2); white-space: nowrap; }

  /* RIGHT: 2x2 VERDICT TILES */
  .win-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6.5px;
    margin-bottom: 5.5px;
  }
  .win-box {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-left: 3px solid var(--gold);
    border-radius: 7px;
    padding: 6px 7.5px;
  }
  .win-box.ice { border-left-color: var(--ice); }
  .win-t { font-size: 8.8px; font-weight: 800; letter-spacing: 0.05em; color: var(--ink-2); white-space: nowrap; }
  .win-m { font-size: 13.5px; font-weight: 800; color: var(--gold); margin: 2px 0; white-space: nowrap; }
  .win-box.ice .win-m { color: var(--ice-bright); }
  .win-d { font-size: 9px; color: var(--ink-2); line-height: 1.26; }

  /* VERIFICATION & ARCHITECTURE TABLE (RIGHT) */
  .gate-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
    margin-bottom: 6px;
  }
  .gate-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: var(--card-2);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 5px;
    padding: 4.8px 8px;
    gap: 6px;
  }
  .gate-k { font-size: 9.8px; font-weight: 600; color: var(--ink-2); white-space: nowrap; }
  .gate-v { font-size: 10px; font-weight: 800; white-space: nowrap; }
  .gate-v .i { color: var(--ice-bright); }
  .gate-v .g { color: var(--gold); }
  .gate-v .s { color: var(--ink-3); font-weight: 600; margin: 0 3px; }

  .plat-note {
    font-size: 9.6px;
    color: var(--ink-2);
    line-height: 1.36;
    padding: 5.5px 8px;
    border-left: 2.5px solid var(--gold);
    background: rgba(231, 202, 112, 0.06);
    border-radius: 0 5px 5px 0;
    margin-bottom: 5.5px;
  }
  .plat-note .i { color: var(--ice-bright); font-weight: 800; }
  .plat-note .g { color: var(--gold); font-weight: 800; }

  /* BOTTOM 4 BADGES */
  .bot-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 5.5px;
  }
  .bbadge {
    background: var(--card-2);
    border: 1px solid var(--gold-dim);
    border-radius: 6px;
    padding: 5px 3px;
    text-align: center;
  }
  .bbadge.ice { border-color: var(--ice-dim); }
  .bb-v { font-size: 12px; font-weight: 800; color: var(--gold); white-space: nowrap; }
  .bbadge.ice .bb-v { color: var(--ice-bright); }
  .bb-l { font-size: 8px; font-weight: 700; color: var(--ink-2); margin-top: 1.5px; white-space: nowrap; }

  /* FOOTER */
  .ftr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-top: 4px;
    border-top: 1px solid var(--rule);
    font-size: 9.5px;
    color: var(--ink-3);
    white-space: nowrap;
  }
  .ftr strong { color: var(--ink-2); font-weight: 700; }
  .ftr .g { color: var(--gold); font-weight: 700; }
</style>
</head>
<body>
<div class="wrap">

  <!-- HEADER -->
  <header class="hdr">
    <div class="hdr-l">
      <div class="brand-lockup">
        <svg width="34" height="34" viewBox="0 0 64 64" fill="none">
          <polygon points="32,4 56,18 56,46 32,60 8,46 8,18" stroke="#E7CA70" stroke-width="3.6" fill="none"/>
          <polygon points="32,14 48,23 48,41 32,50 16,41 16,23" stroke="#E7CA70" stroke-width="2.6" fill="none"/>
          <polyline points="20,25 32,32 44,25" stroke="#E7CA70" stroke-width="2.8" fill="none"/>
          <line x1="32" y1="32" x2="32" y2="50" stroke="#E7CA70" stroke-width="2.8"/>
        </svg>
        <div class="brand-txt">
          <span class="brand-name">BONELLI</span>
          <span class="brand-sub">SYSTEMS</span>
        </div>
      </div>
      <div class="title-block">
        <div class="title-row">
          <div class="hdr-title"><span class="i">QWEN4-35B-A3B</span> <span class="m">vs</span> <span class="g">DEEPSEEK-V4.1-1214</span></div>
          <span class="eng-pill mono">4× NVIDIA DGX SPARK</span>
        </div>
        <div class="hdr-sub">Same 4× GB10 Cluster (512 GB · 1,092 GB/s · 400G CX-7) · Stock Checkpoints (Q4 NVFP4 vs DS Runtime MXFP4+OEA)</div>
      </div>
    </div>
    <div class="hdr-pills mono">
      <div class="hpill ice">
        <div class="hpill-v">QWEN4-35B · 35B</div>
        <div class="hpill-l">W25 DP=4 · SPEED KING</div>
      </div>
      <div class="hpill gold">
        <div class="hpill-v">DS-V4.1 · 552B</div>
        <div class="hpill-l">W5 RING · IQ &amp; 1M KING</div>
      </div>
      <div class="hpill">
        <div class="hpill-v">0.00M SWAP</div>
        <div class="hpill-l">BOTH 10K CHAOS · 7/7</div>
      </div>
    </div>
  </header>

  <!-- TOP 4 HEAD-TO-HEAD KPI CARDS -->
  <section class="kpi-row">
    <div class="kpi ice">
      <div class="kpi-top">
        <span class="kpi-title">MAX GOODPUT SLO</span>
        <span class="badge mono">QWEN4 2.41× / 2.37×</span>
      </div>
      <div class="kpi-val mono"><span class="v-ice">424</span><span class="v-vs">vs</span><span class="v-gold">176</span><span class="kpi-unit">streams</span></div>
      <div class="kpi-sub">6,368 vs 2,679 t/s (2.38×) · Peak 6,368 vs 2,863 (2.22×)</div>
    </div>
    <div class="kpi ice">
      <div class="kpi-top">
        <span class="kpi-title">COLD PREFILL (PEAK → 1M)</span>
        <span class="badge mono">Q4 2.1× · DS 6.1× 1M</span>
      </div>
      <div class="kpi-val mono"><span class="v-ice">42.1K</span><span class="v-vs">vs</span><span class="v-gold">19.6K</span><span class="kpi-unit">t/s</span></div>
      <div class="kpi-sub">4× 64K 37.9K vs 19.6K · 1M: DS 17.3K vs Q4 2.82K (6.1×!)</div>
    </div>
    <div class="kpi ice">
      <div class="kpi-top">
        <span class="kpi-title">SOLO C=1 (THINK OFF)</span>
        <span class="badge mono">UNIFORM · Q4 1.28×</span>
      </div>
      <div class="kpi-val mono"><span class="v-ice">200</span><span class="v-vs">vs</span><span class="v-gold">156</span><span class="kpi-unit">tok/s</span></div>
      <div class="kpi-sub">Code 200 vs 156 · Agent 228 vs 159 · JSON 148 vs 160</div>
    </div>
    <div class="kpi">
      <div class="kpi-top">
        <span class="kpi-title">OPENLLMS IQ v1 (FRESH d=1)</span>
        <span class="badge mono">DS4.1 +6.62 PTS</span>
      </div>
      <div class="kpi-val mono"><span class="v-gold">92.60</span><span class="v-vs">vs</span><span class="v-ice">85.98</span><span class="kpi-unit">IQ</span></div>
      <div class="kpi-sub">DS4.1 Fresh W5 89.04 T2 v2 · 60/60 AIME · &gt;Q4 -best4</div>
    </div>
  </section>

  <!-- 3-COLUMN BODY -->
  <main class="body-grid">

    <!-- LEFT COLUMN: SPEED, CONCURRENCY & PREFILL SHOWDOWN -->
    <section class="panel">
      <div>
        <div class="panel-hdr">
          <div class="panel-title"><span class="dot-ice"></span> SPEED, SLO &amp; 1M PREFILL</div>
          <span class="panel-sub mono">p95 &lt; 2s · &ge; 15/u</span>
        </div>

        <table class="cmp mono">
          <thead>
            <tr>
              <th>Concurrency (OFF)</th>
              <th class="ci">Qwen4 35B</th>
              <th class="cg">DS4.1 552B</th>
              <th>Ratio</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>c=1 Conc (wall)</td><td class="ci">192.0</td><td class="cg">155.0</td><td class="rat">1.24×</td></tr>
            <tr><td>c=32 Aggregate</td><td class="ci">2,517.0</td><td class="cg">1,519.4</td><td class="rat">1.66×</td></tr>
            <tr><td>c=128 Aggregate</td><td class="ci">4,610.1</td><td class="cg">2,480.9</td><td class="rat">1.86×</td></tr>
            <tr><td>c=256 / c=224</td><td class="ci">5,731.3</td><td class="cg">2,862.8</td><td class="rat">2.00×</td></tr>
            <tr class="row-hi"><td>MAX Goodput SLO ★</td><td class="ci">424 · 6,368</td><td class="cg">176 · 2,679</td><td class="rat">2.38×</td></tr>
            <tr><td>Peak Agg (0 err)</td><td class="ci">6,368 (424)</td><td class="cg">2,863 (224)</td><td class="rat">2.22×</td></tr>
          </tbody>
        </table>

        <div class="sub-lbl ice">COLD &amp; WARM PREFILL (16K → 1M) <span class="mini mono">tok/s · 4× DP vs 4× Ring</span></div>
        <table class="cmp mono">
          <thead>
            <tr>
              <th>Context Depth</th>
              <th class="ci">Qwen4 35B</th>
              <th class="cg">DS4.1 552B</th>
              <th>Ratio</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>16K Cold Prefill</td><td class="ci">42,126 (4×)</td><td class="cg">17,796 (0.9s)</td><td class="rat">2.37×</td></tr>
            <tr><td>32K Cold Prefill</td><td class="ci">36,314 (4×)</td><td class="cg">19,161 (1.7s)</td><td class="rat">1.90×</td></tr>
            <tr><td>64K Peak Cold</td><td class="ci">37,862 (4×)</td><td class="cg">19,593 (3.3s)</td><td class="rat">1.93×</td></tr>
            <tr><td>128K Cold Prefill</td><td class="ci">36,606 (4×)</td><td class="cg">19,404 (6.7s)</td><td class="rat">1.89×</td></tr>
            <tr class="row-hi-gold"><td>1M Cold Prefill ★</td><td class="ci">2,820 (368s)</td><td class="cg">17,336 (60.5s)</td><td class="rat">6.15× DS</td></tr>
          </tbody>
        </table>
      </div>

      <div>
        <div class="sub-lbl">C=1 5-WORKLOAD DECODE (THINK OFF) <span class="mini mono">uniform OFF · Ice vs Gold</span></div>
        <div class="solo-grid mono">
          <div class="solo-box"><div class="solo-k">CODE</div><div class="solo-i">199.8</div><div class="solo-g">155.6</div><div class="solo-r">1.28× Q4</div></div>
          <div class="solo-box"><div class="solo-k">AGENTIC</div><div class="solo-i">227.7</div><div class="solo-g">159.2</div><div class="solo-r">1.43× Q4</div></div>
          <div class="solo-box"><div class="solo-k">JSON</div><div class="solo-i">147.9</div><div class="solo-g">160.4</div><div class="solo-r">1.08× DS</div></div>
          <div class="solo-box"><div class="solo-k">CHAT</div><div class="solo-i">118.3</div><div class="solo-g">111.3</div><div class="solo-r">1.06× Q4</div></div>
          <div class="solo-box"><div class="solo-k">PROSE</div><div class="solo-i">109.8</div><div class="solo-g">95.9</div><div class="solo-r">1.14× Q4</div></div>
        </div>

        <div class="roof-grid mono">
          <div class="roof-box gold"><div class="roof-k">1M DEC / WARM</div><div class="roof-v"><span class="i">60</span> / <span class="g">127.3 t/s</span></div><div class="roof-s">DS 68.3ms warm (15.3M)</div></div>
          <div class="roof-box gold"><div class="roof-k">EFFORT LOW SLO</div><div class="roof-v"><span class="g">c=136</span> (2,051)</div><div class="roof-s">DS T=0 · c=104 1,608 T=1</div></div>
          <div class="roof-box ice"><div class="roof-k">CLUSTER POWER</div><div class="roof-v"><span class="i">240W</span> / <span class="g">187W</span></div><div class="roof-s">82°C vs 67°C · 0 swap</div></div>
        </div>
      </div>
    </section>

    <!-- CENTER COLUMN: INTELLIGENCE SHOWDOWN (7 PAIRED BARS + FRONTIER V2) -->
    <section class="panel">
      <div>
        <div class="panel-hdr">
          <div class="panel-title"><span class="dot-gold"></span> INTELLIGENCE SHOWDOWN (IQ v1 + v2)</div>
          <span class="panel-sub mono">Pure d=1 vs d=1 · Stock</span>
        </div>

        <div class="legend-row mono">
          <span class="leg-item"><span class="swatch-g"></span> DS-V4.1-1214 Fresh W5 d=1 (92.60)</span>
          <span class="leg-item"><span class="swatch-i"></span> Qwen4-35B NVFP4 d=1 (85.98)</span>
        </div>
      </div>

      <div class="bars-wrap">
        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">HumanEval-164</span><span class="dtag mono">+3.7 pp</span><span class="dnote mono">W5 162/164 · Fast 99.4%</span></div>
            <div class="dpbar-r mono"><span class="sc-g">98.78%</span><span class="sc-sep">vs</span><span class="sc-i">95.12%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:98.78%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:95.12%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">AIME 25+26</span><span class="dtag mono">+6.7 pp</span><span class="dnote mono">W5 60/60 ★ PERFECT!</span></div>
            <div class="dpbar-r mono"><span class="sc-g">100.00%</span><span class="sc-sep">vs</span><span class="sc-i">93.33%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:100.00%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:93.33%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">IFEval Strict</span><span class="dtag mono">+10.3 pp</span><span class="dnote mono">Q4 -auto: 95.3%</span></div>
            <div class="dpbar-r mono"><span class="sc-g">97.95%</span><span class="sc-sep">vs</span><span class="sc-i">87.68%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:97.95%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:87.68%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">GPQA Diamond</span><span class="dtag mono">+4.0 pp</span><span class="dnote mono">W5 180/198 (0 cut)</span></div>
            <div class="dpbar-r mono"><span class="sc-g">90.91%</span><span class="sc-sep">vs</span><span class="sc-i">86.87%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:90.91%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:86.87%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">MMLU-Pro</span><span class="dtag mono">+0.5 pp</span><span class="dnote mono">179 vs 178 / 200</span></div>
            <div class="dpbar-r mono"><span class="sc-g">89.50%</span><span class="sc-sep">vs</span><span class="sc-i">89.00%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:89.50%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:89.00%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">APPS-Competition</span><span class="dtag mono">+20.0 pp</span><span class="dnote mono">W5 26/30 ★ · Q4 20/30</span></div>
            <div class="dpbar-r mono"><span class="sc-g">86.67%</span><span class="sc-sep">vs</span><span class="sc-i">66.67%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:86.67%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:66.67%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">BFCL v3 Tools</span><span class="dtag mono">+1.2 pp</span><span class="dnote mono">W5 216/256 (0 leak)</span></div>
            <div class="dpbar-r mono"><span class="sc-g">84.38%</span><span class="sc-sep">vs</span><span class="sc-i">83.20%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:84.38%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:83.20%;"></div></div>
          </div>
        </div>
      </div>

      <div>
        <div class="v2-strip mono">
          <div><span class="vk">DS4.1 FRESH W5 T2:</span> <strong>89.04</strong> v2 (<strong>80.0% BBEH</strong>, 91.5% Live, 70.7% MuSR)</div>
          <div><span class="vi">QWEN4 LEGACY V4:</span> <strong>22/23</strong> (95.7% VulcanBench v4 w/ SIM) · FITQ 3.33 PPL</div>
        </div>
        <div class="mode-grid mono">
          <div class="mode-box gold"><div class="mode-k">DS4.1 d=1 v1</div><div class="mode-v">92.60</div><div class="mode-s">&gt;FP8 · Fresh W5 ★</div></div>
          <div class="mode-box gold"><div class="mode-k">DS4.1 v2 T2</div><div class="mode-v">89.04</div><div class="mode-s">1,638 Fresh W5 ★</div></div>
          <div class="mode-box ice"><div class="mode-k">Q4 d=1 NV/Q8</div><div class="mode-v">86.0/85.6</div><div class="mode-s">Pure d=1 stock</div></div>
          <div class="mode-box ice"><div class="mode-k">Q4 -BEST4</div><div class="mode-v">88.40</div><div class="mode-s">89.9 best · 22/23</div></div>
        </div>
      </div>
    </section>

    <!-- RIGHT COLUMN: SILICON PHYSICS, VOXEL & VERDICT -->
    <section class="panel">
      <div>
        <div class="panel-hdr">
          <div class="panel-title"><span class="dot-gold"></span> SILICON PHYSICS &amp; VERDICT</div>
          <span class="panel-sub mono">4× Blackwell GB10</span>
        </div>

        <div class="win-grid">
          <div class="win-box ice">
            <div class="win-t">SPEED &amp; AGENT SWARMS</div>
            <div class="win-m mono">QWEN4 · 2.4× SLO</div>
            <div class="win-d">424 vs 176 SLO · 6.4K vs 2.8K pk<br/>42.1K 4× PF · 424w Voxel (7.5K)</div>
          </div>
          <div class="win-box">
            <div class="win-t">PURE d=1 INTELLIGENCE</div>
            <div class="win-m mono">DS4.1 · +6.62 PTS</div>
            <div class="win-d">92.60 vs 85.98 d=1 (Fresh W5)<br/>60/60 AIME · 86.7 APPS · 89.04v2</div>
          </div>
          <div class="win-box">
            <div class="win-t">1M SINGLE-STREAM KING</div>
            <div class="win-m mono">DS4.1 · 6.1× @ 1M</div>
            <div class="win-d">17.3K (60.5s) vs 2.82K @ 1M ctx<br/>68.3ms warm (15.3M) · 127.3 dec!</div>
          </div>
          <div class="win-box ice">
            <div class="win-t">DISAGG RDMA &amp; SCALE</div>
            <div class="win-m mono">58.6ms CX-7 · DP=4</div>
            <div class="win-d">4× 42G nodes + 24.5 GB/s RDMA<br/>vs 1× 552B + 96G NVMe Engram</div>
          </div>
        </div>

        <div class="sub-lbl">HEAD-TO-HEAD ARCHITECTURE &amp; PROOF</div>
        <div class="gate-list mono">
          <div class="gate-row"><span class="gate-k">Model Scale / Topology</span><span class="gate-v"><span class="i">35B DP=4</span><span class="s">vs</span><span class="g">552B Ring</span></span></div>
          <div class="gate-row"><span class="gate-k">Engine &amp; Weight Format</span><span class="gate-v"><span class="i">Basalt FP4</span><span class="s">vs</span><span class="g">Pico FP8/4</span></span></div>
          <div class="gate-row"><span class="gate-k">Voxel Race 8w (Wall · Pk)</span><span class="gate-v"><span class="i">2m28 · 1.6K</span><span class="s">vs</span><span class="g">8m38 · 785</span></span></div>
          <div class="gate-row"><span class="gate-k">Voxel MAX SLO Worlds</span><span class="gate-v"><span class="i">424w · 7.5K</span><span class="s">vs</span><span class="g">104w · 83GL</span></span></div>
          <div class="gate-row"><span class="gate-k">Fidelity / Runtime Mode</span><span class="gate-v"><span class="i">104/104 CU</span><span class="s">·</span><span class="g">.0109 KL</span></span></div>
          <div class="gate-row"><span class="gate-k">10K Chaos &amp; tool_audit</span><span class="gate-v"><span class="i">10K · 7/7</span><span class="s">·</span><span class="g">10K · 7/7</span></span></div>
        </div>
      </div>

      <div>
        <div class="plat-note">
          <span class="i">Pick Qwen4-35B (DP=4)</span> for 400+ agent swarms, 59ms CX-7 RDMA &amp; 42K parallel prefill (2.4× SLO, 424w Voxel). <span class="g">Pick DS-V4.1-1214 W5 (Ring)</span> for 60s 1.048M context, 68ms warm 1M &amp; frontier d=1 IQ (6.1× 1M PF, 92.60 v1 / 89.04 v2).
        </div>
        <div class="bot-grid mono">
          <div class="bbadge ice"><div class="bb-v">2.4× SLO</div><div class="bb-l">424 vs 176 str</div></div>
          <div class="bbadge"><div class="bb-v">6.1× 1M</div><div class="bb-l">17.3K vs 2.8K</div></div>
          <div class="bbadge"><div class="bb-v">+6.62 IQ</div><div class="bb-l">92.60 vs 85.98</div></div>
          <div class="bbadge ice"><div class="bb-v">4.1× VR</div><div class="bb-l">424w vs 104w</div></div>
        </div>
      </div>
    </section>

  </main>

  <!-- FOOTER -->
  <footer class="ftr">
    <div><strong>Bonelli Systems</strong> · Applied AI Engineering · <strong>bonellisystems.com</strong> · Standard: <span class="g">bonellisystems/openllms-bench</span></div>
    <div class="mono">Qwen4 W25 (Basalt 53968882) vs DeepSeek-V4.1-1214 W5 (Pico v2 5b4b673) · 4K Retina (3840×2160)</div>
  </footer>

</div>
</body>
</html>
"""

def main() -> None:
    HTML_PATH.write_text(HTML, encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", args=["--disable-gpu", "--font-render-hinting=none"])
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=3)
        page.goto(HTML_PATH.as_uri(), wait_until="networkidle")
        page.evaluate("() => document.fonts.ready")
        page.wait_for_timeout(500)
        page.screenshot(path=str(PNG_PATH), full_page=False)
        browser.close()
    im = Image.open(PNG_PATH)
    assert im.size == (3840, 2160), f"Expected 3840x2160, got {im.size}"
    if ART_PATH:
        shutil.copy2(PNG_PATH, ART_PATH)
    print(f"OK: {PNG_PATH} ({im.size[0]}x{im.size[1]}, {PNG_PATH.stat().st_size:,} bytes)")

if __name__ == "__main__":
    main()
