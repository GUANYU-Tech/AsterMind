export const gopsPerUnit = {OPS: 1e-9, KOPS: 1e-6, MOPS: 1e-3, GOPS: 1, TOPS: 1e3}
export type ThroughputUnit = keyof typeof gopsPerUnit
export type ThroughputPresetChoice = {id:string; percent:number | undefined}
export type VLMHardwareId = 'nvidia_h200'|'metax_c500'
interface ComputePreset {id:string;name:string;peakTflops?:number;vlmHardwareId?:VLMHardwareId}

const unitsDescending = (Object.keys(gopsPerUnit) as ThroughputUnit[]).reverse()
const formatNumber = new Intl.NumberFormat(undefined, {maximumSignificantDigits:8})

export function throughputUnit(gops:number):ThroughputUnit {
  return unitsDescending.find(unit => gops >= gopsPerUnit[unit]) ?? 'OPS'
}

export function formatThroughput(gops:number) {
  const unit = throughputUnit(gops)
  return `${formatNumber.format(gops / gopsPerUnit[unit])} ${unit}`
}

export const computePresets:Record<'cpu'|'gpu',ComputePreset[]> = {
  cpu: [
    // Single socket, theoretical FP32 at base clock (AMD Roofline and Intel AVX-512 specs).
    {id:'epyc-9654', name:'AMD EPYC 9654 (2.4 GHz)', peakTflops:7.3728},
    {id:'xeon-8480', name:'Intel Xeon Platinum 8480+ (2.0 GHz)', peakTflops:7.168},
    // Fujitsu A64FX product catalog, single precision at 2.2 GHz.
    {id:'a64fx', name:'Fujitsu A64FX (2.2 GHz)', peakTflops:6.8},
  ],
  gpu: [
    {id:'h200-sxm', name:'NVIDIA H200 SXM', peakTflops:67, vlmHardwareId:'nvidia_h200'},
    // NVIDIA RTX Blackwell GPU Architecture, Appendix A, non-tensor FP32.
    {id:'rtx-5090', name:'NVIDIA GeForce RTX 5090', peakTflops:104.8},
    {id:'mtt-s80', name:'摩尔线程 / Moore Threads MTT S80', peakTflops:14.7},
    {id:'metax-c500', name:'沐曦曦云 C500', vlmHardwareId:'metax_c500'},
    // NVIDIA A100 product specifications, single precision.
    {id:'a100', name:'NVIDIA A100', peakTflops:19.5},
  ],
}
