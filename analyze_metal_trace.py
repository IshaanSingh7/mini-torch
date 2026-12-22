#!/usr/bin/env python3
"""Export and summarize Instruments tables, using only Python standard library."""
import argparse, collections, pathlib, re, subprocess, sys, xml.etree.ElementTree as ET, math, statistics

def tag(e): return e.tag.rsplit('}', 1)[-1]
def norm(s): return re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')
def number(s):
    try:
        v=float(s); return v if math.isfinite(v) else None
    except (ValueError, TypeError): return None

def quant(a,p):
    a=sorted(a); return a[round((len(a)-1)*p)] if a else 0

def describe(a, scale=1):
    if not a: return 'no values'
    return 'n=%d sum=%.3f mean=%.3f p50=%.3f p95=%.3f p99=%.3f max=%.3f' % (len(a),sum(a)/scale,statistics.mean(a)/scale,quant(a,.5)/scale,quant(a,.95)/scale,quant(a,.99)/scale,max(a)/scale)

def union(intervals):
    end=None; total=0; gaps=[]
    for a,b in sorted(intervals):
        if end is None: total+=b-a; end=b
        elif a>end: gaps.append(a-end); total+=b-a; end=b
        elif b>end: total+=b-end; end=b
    return total,gaps

def export(trace,out,opts):
    cmd=['xcrun','xctrace','export','--input',str(trace),'--output',str(out)]+opts
    if out.exists(): out.unlink()
    r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    if r.returncode or not out.exists(): raise RuntimeError((r.stderr+' '+r.stdout).strip()[:1600])

def parse(path):
    # IDs are scoped to an exported node/table. Preserve children of referenced elements.
    refs={}; nodes=[]; rows=[]; cols=[]; current=''
    def resolve(e): return refs.get(e.get('ref'),e) if e is not None else None
    def val(e):
        e=resolve(e)
        return (e.get('fmt') or (e.text or '').strip() or e.get('name') or '') if e is not None else ''
    def raw(e):
        e=resolve(e); return (e.text or '').strip() if e is not None else ''
    for ev,e in ET.iterparse(path,events=('start','end')):
        t=tag(e)
        if ev=='start':
            if t=='node': refs={}; rows=[]; cols=[]; current=e.get('xpath','')
            continue
        if e.get('id'): refs[e.get('id')]=e
        if t=='schema':
            cols=[]
            for c in e:
                if tag(c)=='col':
                    d={tag(x):(x.text or '') for x in c}; cols.append((d.get('mnemonic') or d.get('name') or '?',d.get('engineering-type',''),d.get('name','')))
        elif t=='row':
            cells=[]
            for i,c in enumerate(e):
                name,typ,label=cols[i] if i<len(cols) else (tag(c),tag(c),tag(c))
                obj=resolve(c); frames=[]
                if 'backtrace' in norm(name+' '+typ+' '+tag(c)) and obj is not None:
                    for f in obj.iter():
                        f=resolve(f)
                        if tag(f) in ('frame','symbol','stack-frame'):
                            s=f.get('name') or f.get('fmt') or (f.text or '').strip()
                            if s: frames.append(s)
                    if not frames and val(c): frames=[val(c)]
                cells.append((norm(name),norm(typ),val(c),raw(c),frames))
            rows.append(cells); e.clear()
        elif t=='node':
            nodes.append((current,cols,rows)); e.clear()
    return nodes

def summarize(schema, cols, rows, target, start, end, top):
    print('  columns:', ', '.join('%s [%s]'%(n,t) for n,t,_ in cols))
    print('  exported rows:',len(rows))
    groups=collections.Counter(); durations=collections.defaultdict(list); intervals=[]; numeric=collections.defaultdict(list); leaf=collections.Counter(); inclusive=collections.Counter(); categories=collections.Counter(); sample_stacks=0; kept=0; unknown_process=0; samples=[]; examples=[]; proc_counts=collections.Counter(); bytes_by_group=collections.defaultdict(list)
    for cells in rows:
        def matching(pred): return next((c for c in cells if pred(c[0],c[1])),None)
        def num(c): return number(c[3]) if c else None
        def display(c): return c[2] if c else ''
        process=matching(lambda n,t: n in ('process','target-process','owner-process') or t=='process')
        proc=display(process); proc_counts[proc or '(not exported)']+=1
        if target and proc and target.lower() not in proc.lower(): continue
        if not proc: unknown_process+=1
        ts=matching(lambda n,t: n in ('start-time','sample-time','event-time','timestamp','time') or t in ('start-time','sample-time','event-time'))
        dur=matching(lambda n,t: n in ('duration','event-duration','gpu-duration') or t=='duration')
        stop=matching(lambda n,t:n in ('end-time','stop-time') or t=='end-time')
        a=num(ts); d=num(dur); b=num(stop)
        if d is None and a is not None and b is not None: d=b-a
        if a is not None and (a+(max(0,d) if d is not None else 0)<start or a>=end): continue
        kept+=1
        if len(examples)<2: examples.append(' | '.join(c[0]+'='+c[2][:100] for c in cells if c[2]))
        labels=[]
        for c in cells:
            n,t,v,r,f=c
            if v and (n in ('event','event-type','name','label','command','command-type','kernel','kernel-name','encoder','encoder-type','state','resource-type','operation','category','function-name','thread-state') or any(k in n for k in ('kernel-name','command-buffer-label','event-name','encoder-label'))): labels.append(n+'='+v)
        group=' | '.join(labels)[:250] or '(no event label)'; groups[group]+=1
        if d is not None and d>=0:
            clipped=d
            if a is not None:
                lo=max(a,start); hi=min(a+d,end); clipped=max(0,hi-lo)
                if hi>lo: intervals.append((lo,hi))
            durations[group].append(clipped)
        if a is not None: samples.append(a)
        for n,t,v,r,f in cells:
            x=number(r)
            if x is not None and (any(k in n+' '+t for k in ('utilization','occupancy','bandwidth','frequency','power','percent','counter','bytes','memory-size','resource-size','allocated-size')) or n=='size'):
                numeric[n+' ['+t+']'].append(x)
                if 'bytes' in t or 'byte' in n or n in ('size','resource-size','allocation-size'): bytes_by_group[group].append(x)
            if f:
                sample_stacks+=1; leaf[f[0]]+=1
                inclusive.update(set(f))
                stack=' '.join(f).lower()
                for label,pattern in [('wait/synchronization',r'waituntilcompleted|wait_until|semaphore_wait|mach_msg|__psynch'),('allocation/free',r'newbuffer|tensor_storage|malloc|operator new|operator delete|dealloc'),('dispatch/driver',r'newcommandbuffer|dispatchthreads|metal_ops|commandencoder|commit'),('batch/indexing',r'select_rows|offset_from_flat|data_at'),('autograd',r'backward|topological|accumulate_grad'),('gradient clearing',r'zero_grad'),('pipeline loading',r'load_kernel|newcomputepipeline|newlibrary')]:
                    if re.search(pattern,stack): categories[label]+=1
    print('  processes before filtering:',proc_counts.most_common(8))
    print('  retained rows:',kept,'(without process field:',unknown_process,')')
    for x in examples: print('  example:',x)
    if samples: print('  observed timestamps: %.6f–%.6f s'%(min(samples)/1e9,max(samples)/1e9))
    print('  most frequent event labels:')
    for k,n in groups.most_common(top): print('   ',n,k)
    if durations:
        print('  interval durations (ms; sums can overlap):')
        for k,a in sorted(durations.items(),key=lambda x:sum(x[1]),reverse=True)[:top]: print('   ',k,describe(a,1e6))
    if intervals:
        covered,gaps=union(intervals); lo=min(a for a,b in intervals); hi=max(b for a,b in intervals); span=hi-lo
        print('  union of ALL table intervals: %.3f ms / %.3f ms observed span (%.2f%%); NOT automatically GPU busy time'%(covered/1e6,span/1e6,100*covered/span if span else 0))
        print('  gaps between merged intervals (ms):',describe(gaps,1e6))
        if math.isfinite(end) and end>start: print('  interval coverage of requested window: %.2f%%'%(100*covered/(end-start)))
    for k,a in numeric.items(): print('  numeric field',k,describe(a),'(raw units; sum may not be meaningful)')
    for k,a in sorted(bytes_by_group.items(),key=lambda x:sum(x[1]),reverse=True)[:top]: print('  size values by event:',k,describe(a),'(raw units)')
    if sample_stacks:
        print('  backtrace-bearing rows:',sample_stacks,'(counts, not elapsed time; categories overlap)')
        for label,c in [('leaf frames',leaf),('inclusive frames',inclusive),('stack categories',categories)]:
            print('  '+label+':')
            for k,n in c.most_common(top): print('    %6d %6.2f%% %s'%(n,100*n/sample_stacks,k))
    elif 'profile' in schema or 'sample' in schema: print('  WARNING: no usable symbolized backtraces detected')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('trace',type=pathlib.Path); p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('trace_analysis')); p.add_argument('--run',type=int,default=1); p.add_argument('--process',default='test_gpu_training_mnist'); p.add_argument('--start',type=float,default=3.0); p.add_argument('--end',type=float,default=8.0); p.add_argument('--all-tables',action='store_true'); p.add_argument('--top',type=int,default=15); p.add_argument('--reuse',action='store_true',help='Reuse existing exported XML from this same trace/run'); args=p.parse_args()
    if not args.trace.exists(): p.error('Trace not found: '+str(args.trace))
    if args.start<0 or args.end<=args.start: p.error('Require 0 <= start < end')
    args.out.mkdir(parents=True,exist_ok=True); toc=args.out/'toc.xml'
    if not args.reuse or not toc.exists(): export(args.trace,toc,['--toc'])
    root=ET.parse(toc).getroot(); runs=[r for r in root.iter() if tag(r)=='run' and r.get('number')==str(args.run)]
    if not runs: p.error('Run not found in TOC')
    tables=[e for e in runs[0].iter() if tag(e)=='table' and e.get('schema')]; schemas=list(dict.fromkeys(e.get('schema') for e in tables))
    print('TRACE:',args.trace,'RUN:',args.run,'WINDOW:',args.start,args.end,'seconds','PROCESS:',args.process or '(all)'); print('All available tables:',', '.join(schemas)); print('Timestamp/duration calculations assume standard xctrace nanosecond interval fields; inspect column types and examples.'); print('Process-less tables may include system-wide activity. No interval coverage is interpreted as GPU utilization without schema verification.')
    wanted=re.compile(r'metal|gpu|time-profile|cpu-profile|time-sample|thread|schedul|thermal|alloc|memory|resource|signpost|counter|system-load|cpu-usage',re.I)
    failed=[]
    for i,s in enumerate(schemas):
        if not args.all_tables and not wanted.search(s): continue
        path=args.out/('%03d_%s.xml'%(i,norm(s)))
        print('\n===',s,'===',flush=True); print('Export/analyze '+s,file=sys.stderr,flush=True)
        try:
            if not args.reuse or not path.exists():
                if '"' in s: raise ValueError('Unsupported quote in schema name')
                xpath='/trace-toc/run[@number="%d"]/data/table[@schema="%s"]'%(args.run,s)
                export(args.trace,path,['--xpath',xpath])
            nodes=parse(path)
            if not nodes: print('  No exported nodes')
            for j,(xp,cols,rows) in enumerate(nodes):
                print('  node',j+1,xp); summarize(s,cols,rows,args.process,args.start*1e9,args.end*1e9,args.top)
        except Exception as exc:
            failed.append(s); print('  ERROR:',str(exc))
    print('\nFAILED TABLES:',failed or 'none'); print('Raw XML directory:',args.out); print('Done.')
if __name__=='__main__': main()
