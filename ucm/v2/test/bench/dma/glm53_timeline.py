"""Device event windows and an offline report for the GLM-5.3 benchmark."""

import csv
import json
import math


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def duration(intervals):
    return sum(e - s for s, e in union(intervals))


def overlap(left, right):
    return duration(left) + duration(right) - duration(left + right)


def analyze(path, row, trace_ms):
    """Use the NPU clock exclusively for overlap. Validate slot dependency edges."""
    with path.open(newline="") as f:
        data = list(csv.DictReader(f))
    n = row["blocks"]
    if len(data) != n * 2 or not math.isfinite(trace_ms) or trace_ms <= 0:
        raise ValueError("incomplete trace")
    device, cpu = {}, {}
    for r in data:
        b = int(r["block"])
        key = (b, r["stage"])
        if (
            not 0 <= b < n
            or r["stage"] not in ("h2d", "scatter")
            or key in device
            or int(r["lane"]) != b % 4
            or int(r["worker"]) != b % row["threads"]
        ):
            raise ValueError("invalid trace key")
        device[key] = (int(r["device_start_us"]), int(r["device_end_us"]))
        cpu[key] = (int(r["cpu_start_ns"]), int(r["cpu_end_ns"]))
        for s, e in (device[key], cpu[key]):
            if s <= 0 or s > e:
                raise ValueError(f"invalid timestamp at {key}")
    for b in range(n):
        if device[b, "scatter"][0] < device[b, "h2d"][1]:
            raise ValueError(f"scatter before H2D completion at block {b}")
        if b >= 8 and device[b, "h2d"][0] < device[b - 8, "scatter"][1]:
            raise ValueError(f"early staging slot reuse at block {b}")
        for stage in ("h2d", "scatter"):
            if b >= 4 and device[b, stage][0] < device[b - 4, stage][1]:
                raise ValueError(f"out of order {stage} markers on lane {b%4}")

    h = [device[b, "h2d"] for b in range(n)]
    d = [device[b, "scatter"] for b in range(n)]
    origin = min(s for s, _ in h)
    span = max(e for _, e in d) - origin
    if not duration(h) or not duration(d) or span > trace_ms * 1000 * 1.05 + 10:
        raise ValueError("check device event resolution and timestamp units")
    # Global intervals must be merged before intersection. For same-lane
    # coverage, accumulate each lane's overlap and its own H2D denominator.
    both = overlap(h, d)
    same = sum(overlap(h[i::4], d[i::4]) for i in range(4))
    stats = dict(
        case=row["case"],
        trace_ms=trace_ms,
        overhead_vs_base_p50_pct=100 * (trace_ms / row["total_p50_ms"] - 1),
        device_span_ms=span / 1000,
        h2d_union_ms=duration(h) / 1000,
        scatter_union_ms=duration(d) / 1000,
        intersect_ms=both / 1000,
        global_h2d_covered_pct=100 * both / duration(h),
        lane_h2d_covered_pct=100 * same / sum(e - s for s, e in h),
        outside_windows_ms=(span - duration(h + d)) / 1000,
    )
    cpu_origin = min(s for s, _ in cpu.values())
    bars = []
    for (b, stage), (s, e) in sorted(device.items()):
        cs, ce = cpu[b, stage]
        bars.append(
            [
                b,
                int(stage == "scatter"),
                round((cs - cpu_origin) / 1000, 3),
                round((ce - cpu_origin) / 1000, 3),
                s - origin,
                e - origin,
            ]
        )
    return {"stats": stats, "bars": bars}


def report(out, means, timelines, failed):
    payload = json.dumps(
        dict(rows=means, traces=timelines, failed=failed), allow_nan=False
    )
    (out / "report.html").write_text(
        HTML.replace("__DATA__", payload), encoding="utf-8"
    )


HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A5 · GLM-5.3 搬运实验</title>
<style>
*{box-sizing:border-box}body{font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;background:#f4f7f9;color:#182f42;margin:0}
main{max-width:1200px;margin:auto;padding:32px 3%}h1,h2,p{margin:0 0 12px}h1{font-size:28px}h2{font-size:19px}
small,p,th{color:#496476}small{font-size:13px}section{background:white;border:1px solid #dfe6eb;border-radius:12px;padding:20px;margin:18px 0;overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:right;border-bottom:1px solid #edf1f4;padding:8px 10px}td:first-child,th:first-child{text-align:left}
td.bar{min-width:170px;background:linear-gradient(to right,#cbede6 var(--v),transparent var(--v));font-weight:650}
label{display:inline-flex;align-items:center;gap:5px;margin:0 16px 12px 0}select{padding:6px;color:inherit}
svg{width:100%;min-width:740px;display:block}#error{color:#a33713}#stats{font-weight:650}#scope{font-size:13px}
</style><main>
<small>ASCEND A5 &nbsp; / &nbsp; GLM-5.3 &nbsp; / &nbsp; WHOLE BLOCK</small>
<h1>搬运耗时与流水重叠</h1>
<p id="config"></p><p id="error"></p>
<section id="end"><h2>端到端传输</h2></section>
<section id="control"><h2>单阶段对照</h2><p>整块 H2D 写入连续 HBM。分发对照从 8 个预置槽位循环读取，写入全部目标地址。两项均未完成完整加载。</p></section>
<p>带宽按每轮有效字节除以平均总时间计算。各项 P50 分别取中位数后跨重复取均值。CPU 时间为各提交线程之和，可超过墙钟时间。</p>
<section id="trace" hidden><h2>流水时间轴</h2>
<label>方案<select id="which"></select></label>
<label>放大倍数<select id="zoom"><option>1</option><option>4</option><option>16</option><option>64</option></select></label>
<label>位置<input type="range" min="0" max="1000" value="0" id="pan"></label>
<p id="stats"></p><p id="scope"></p>
<svg id="plot" viewBox="0 0 1100 457" role="img" aria-label="CPU 和 NPU 每条流水上的 H2D 与分发时序"></svg>
<small>两条时间轴各自从首个标记归零，不能据此计算 CPU 到 NPU 的延迟。悬停可查看 Block 和时长。NPU 窗口内可能包含等待下发的空档，不能据此推算引擎利用率。重叠比例的分母为 H2D 窗口时长。</small>
</section></main>
<script>
const data=__DATA__, $=id=>document.getElementById(id), f=v=>Number(v).toFixed(2);
const names={"packed-h2d":"整块 H2D","async-only":"仅分发 · Async","triton-only":"仅分发 · Triton",
"direct-1t":"逐 Tensor H2D","direct-4t":"逐 Tensor H2D","async-bounce":"整块 H2D + Async 顺序",
"triton-bounce":"整块 H2D + Triton 顺序","triton-pipe":"整块 H2D + Triton 流水"};
const label=r=>(names[r.case]||"整块 H2D + Async 流水")+" · "+r.threads+" 线程";
$("config").textContent=data.rows[0].blocks+" Block × 120 IO　 /　4 组流　 /　单卡";
if(data.failed.length)$("error").textContent="未完成的测试　"+data.failed.join(", ");
for(const id of ["end","control"]){
 const rows=data.rows.filter(r=>["packed-h2d","async-only","triton-only"].includes(r.case)===(id==="control"));
 if(!rows.length){$(id).hidden=true;continue}
 const best=Math.max(...rows.map(r=>r.GBps));
 let table="<table><tr><th>方案</th><th>GB/s</th><th>总 P50 · ms</th><th>下发 · ms</th><th>完成等待 · ms</th><th>提交 CPU · ms</th></tr>";
 for(const r of rows.sort((a,b)=>b.GBps-a.GBps)){
 table+='<tr><td>'+label(r)+'</td><td class="bar" style="--v:'+100*r.GBps/best+'%">'+f(r.GBps)+'</td>'+
 [r.total_p50_ms,r.submit_p50_ms,r.wait_p50_ms,r.submit_cpu_sum_p50_ms].map(v=>"<td>"+f(v)+"</td>").join("")+"</tr>";
 }
 $(id).insertAdjacentHTML("beforeend",table+"</table>");
}
for(const name of Object.keys(data.traces))$("which").add(new Option(label(data.rows.find(r=>r.case===name)),name));
function plot(){
 const {bars,stats:s}=data.traces[$("which").value], z=+$("zoom").value;
 const worker=data.rows.find(r=>r.case===s.case).threads;
 const end=Math.max(...bars.map(b=>Math.max(b[3],b[5]))), width=end/z, left=(end-width)*$("pan").value/1000;
 $("stats").textContent="同组 H2D 重叠 "+f(s.lane_h2d_covered_pct)+"%　跨全部流 "+f(s.global_h2d_covered_pct)+"%　全局交集 "+f(s.intersect_ms)+" ms";
 $("scope").textContent="独立采样轮 "+f(s.trace_ms)+" ms　相对基准 P50 变化 "+f(s.overhead_vs_base_p50_pct)+"%　｜　蓝色 H2D　橙色分发";
 let svg='<g fill="#355165" font-size="13">';
 for(let i=0;i<=8;i++){const x=146+i*115;svg+='<path d="M'+x+' 28V448" stroke="#e2eaf0"/><text x="'+x+'" y="18" text-anchor="middle">'+f((left+i*width/8)/1000)+' ms</text>'}
 let line=0;
 for(const plane of [0,1]){
 const count=plane?4:worker;
 svg+='<text x="0" y="'+(46+line*21)+'" font-weight="bold">'+(plane?"NPU 事件窗口":"CPU 下发")+'</text>';line++;
 for(let i=0;i<count;i++)for(let stage=0;stage<2;stage++){
 const y=33+line++*21;
 svg+='<text y="'+(y+13)+'">'+(plane?"组 ":"线程 ")+i+(stage?" · Scatter":" · H2D")+'</text>';
 for(const b of bars){
 if(b[0]%count!==i||b[1]!==stage)continue;
 const a=b[2+plane*2],e=b[3+plane*2];
 if(e<left||a>left+width)continue;
 const x=146+920*Math.max(0,(a-left)/width),w=146+920*Math.min(1,(e-left)/width)-x;
 svg+='<rect x="'+x+'" y="'+y+'" width="'+Math.max(0.5,w)+'" height="15" fill="'+(stage?"#d78026":"#2368b4")+'"><title>Block '+b[0]+' · '+f(e-a)+' µs</title></rect>';
 }
 }
 line++;
 }
 $("plot").innerHTML=svg+"</g>";
 $("plot").setAttribute("viewBox","0 0 1100 "+(30+line*21));
}
if($("which").length){$("trace").hidden=false;for(const k of ["which","pan","zoom"])$(k).oninput=plot;plot()}
</script></html>"""
