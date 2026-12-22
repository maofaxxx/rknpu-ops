from pathlib import Path
root=Path(__file__).resolve().parent
addresses={0x1088,0x1110,0x4018,0x5020,0x5024}
lines=['#pragma once','#include <cstdint>','// Captured RK3576 Conv group=768, kernel=1x7, FP16, input/output NC1W8.',
       '// Address fields have been cleared and must be patched at runtime.']
for time in (141,161,481):
    tasks=[]
    for line in (root/f'dw_trace_{time}.log').read_text().splitlines():
        if line.startswith('TASK '):
            tasks.append([])
        elif tasks and line.startswith('R '):
            _,target,reg,value=line.split()
            target,reg,value=map(lambda x:int(x,16),(target,reg,value))
            tasks[-1].append((target,reg,value))
    assert len(tasks[0])==143,len(tasks[0])
    variants=[(str(time),tasks[0][:139])]
    if time==481:
        assert len(tasks[2])==34
        overrides={(a,r):v for a,r,v in tasks[2][:30]}
        variants.append(('481Tail',[(a,r,overrides.get((a,r),v)) for a,r,v in tasks[0][:139]]))
    for label,registers in variants:
        entries=[(target<<48)|((0 if reg in addresses else value)<<16)|reg for target,reg,value in registers]
        lines.append(f'static constexpr uint64_t kOvcDw{label}[] = {{')
        for i in range(0,139,4):lines.append('    '+', '.join(f'0x{x:016x}ull' for x in entries[i:min(i+4,139)])+',')
        lines.append('};')
(root/'ovc_native_dw_templates.h').write_text('\n'.join(lines)+'\n')
