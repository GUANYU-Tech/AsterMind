import { ref, watchEffect } from 'vue'
import type {EventRow,Mission,Scene} from './archive'
const saved=localStorage.getItem('astermind-v2-language')
export const en=ref(saved==='en')
export const tr=(zh:string, english:string)=>en.value?english:zh
watchEffect(()=>{
  document.documentElement.lang=en.value?'en':'zh-CN'
  localStorage.setItem('astermind-v2-language',en.value?'en':'zh')
})
const stages:Record<string,[string,string]>={
  delivery_deadline_missed:['无法在交付截止前收齐','Ground receipt deadline missed'],received_late:['地面逾期收齐','Received after deadline'],
  no_camera:['没有可用于拍摄的光学相机','No eligible optical camera'],no_image_processor:['没有可用的图像处理设备','No image processor'],
  vlm_invalid_rgb_bands:['请检查 RGB 波段编号与相机波段数是否匹配','Check the RGB band mapping against the camera'],
  vlm_requires_image_size:['缺少相机原图尺寸','Camera image size is unavailable'],
  vlm_context_exceeded:['视觉、文本输入和输出 token 合计超过模型上限','The image, text input, and output tokens exceed the model context limit'],
  processor_wait:['等待算力设备','Waiting for compute device'],
  vlm_requires_rgb:['VLM 需要三波段 RGB 相机','The VLM requires a three-band RGB camera'],
  vlm_requires_supported_gpu:['执行星需配置 H200 SXM 或沐曦 C500','The processing satellite needs an H200 SXM or MetaX C500'],
  vlm_requires_h200:['执行星需要配置 H200 SXM','The processing satellite needs an H200 SXM'],
  earthdial_requires_rgb:['EarthDial 需要三波段 RGB 相机','EarthDial requires a three-band RGB camera'],
  earthdial_requires_h200:['执行星需要配置 H200 SXM','The processing satellite needs an H200 SXM'],
  vision_encoding:['视觉编码与投影','Vision encoding and projection'],prefill:['输入预填充','Prefill'],decode:['逐 token 生成','Decode'],
  no_compute_satellite:['没有可用的跨星处理卫星','No eligible computing satellite'],
  'communication deadline exceeded':['通信未能在截止时刻前完成','Communication deadline exceeded'],
  horizon_end:['仿真结束时仍未交付','Undelivered at simulation end'],uplink_failed:['上注失败','Uplink failed'],no_route:['无可用通信路径','No communication route'],
  submitted:['请求提交','Submitted'], awaiting_uplink:['等待上注','Awaiting uplink'], uplink:['指令上注','Uplink'], uplink_received:['指令到星','Command received'],
  slewing:['开始机动','Slew started'], settling:['开始稳定','Settling'], captured:['拍摄曝光','Exposure'], returning:['姿态回转','Returning'], nadir:['恢复对地','Nadir restored'],
  image_ready:['影像入库就绪','Image stored and ready'],image_unlocked:['影像解锁','Image unlocked'],
  storage_full:['星上存储空间不足','Onboard storage is full'],no_image_storage:['拍摄卫星未配置星上存储','No storage on imaging satellite'],
  demo_compress:['裁剪／压缩后回图','Crop or compress, return an image'],
  demo_vlm:['VLM 读图后回文字','VLM, return text'],demo_detect:['目标检测','Object detection'],
  demo_result_image:['图片','Image'],demo_result_text:['文字','Text'],demo_result_detections:['目标列表','Detection list'],
  processing:['星上处理','Processing'], processed:['处理完成','Processed'], awaiting_downlink:['等待下传','Awaiting downlink'], downlink:['数据下传','Downlink'],
  received:['地面收齐','Delivered'], rejected:['排期拒绝','Rejected'], failed:['执行失败','Failed'], pending:['未提交','Pending'],waiting:['等待','Waiting'],attitude:['姿态准备','Pointing'],
  offload:['跨星传输','Offload'], offload_received:['算力星收齐','Compute node received'],awaiting_offload:['等待跨星传输','Awaiting offload'],
  uplink_retry:['重试上注','Uplink retry'],downlink_retry:['重试下传','Downlink retry'],offload_retry:['重试跨星','Offload retry'],
  no_uplink_window:['没有可用上注窗口','No uplink window'],target_below_horizon:['目标在地平线以下','Target below horizon'],
  attitude_conflict:['姿态机动冲突','Pointing conflict'],no_downlink_window:['没有可用下传窗口','No downlink window'],
  no_offload_window:['没有可用跨星窗口','No offload window'],uplink_late:['指令无法及时到星','Command arrives too late'],input_received:['处理输入已收齐','Processing input received'],
  imaging_conflict:['拍摄资源冲突','Imaging conflict'], raw:['原图回传','Return original image'],crop:['星上裁剪','Crop'],compress:['星上压缩','Compression'],remote:['跨星处理','Remote processing']
}
export function label(key:string) {return stages[key]?tr(...stages[key]):key}
export function reasonText(mission:Mission,event?:EventRow) {
  const plan=mission.plan
  const reason=event?event.reason:plan.reason
  if(!reason)return ''
  if(reason==='delivery_deadline_missed'&&mission.request.delivery_deadline_s!=null){
    const due=stamp(mission.request.delivery_deadline_s)
    return tr(`地面无法在截止时刻 ${due} 秒前收齐`,`Ground receipt cannot meet the ${due} s deadline`)
  }
  if((!event||event.stage==='rejected')&&reason===plan.reason){
    const ids=plan.blocking_tasks?.join(tr('、',', '))
    if(ids){
      if(reason==='attitude_conflict')return tr(`姿态机动与任务 ${ids} 冲突`,`Pointing conflicts with ${ids}`)
      return tr(`${label(reason)}（冲突任务 ${ids}）`,`${label(reason)} (blocking tasks: ${ids})`)
    }
    if(reason==='attitude_conflict')return tr('姿态机动冲突（归档未记录冲突任务编号）','Pointing conflict (blocking task ID unavailable)')
  }
  return label(reason)
}
export function stamp(t:number) {return Number(t.toFixed(6)).toString()}
export function nodeName(id:string,scene?:Scene){
  const platform=scene?.actors[id]?.platform
  if(platform){
    const family=platform.kind==='compute'?tr('计算星','Compute satellite'):platform.kind==='remote_sensing'?tr('遥感星','Imaging satellite'):platform.kind==='communication'?tr('通信星','Relay satellite'):tr('卫星','Satellite')
    return family+' '+id.replace(/^(EO|CPU|COM)-(?=\d)/,'')
  }
  if(scene?.stations.some(s=>s.ingress_id===id) || id.startsWith('GS-')){
    const city=id.replace(/^GS-/,'').replaceAll('-',' ')
    return tr(city+' 地面站',city+' station')
  }
  return id
}
