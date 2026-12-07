import {ref,onUnmounted} from 'vue'
export function useClock(duration:number){
  const time=ref(0),playing=ref(false),speed=ref(1),slow=ref(false)
  let frame=0
  function pause(){
    cancelAnimationFrame(frame)
    playing.value=false
    slow.value=false
  }
  function seek(t:number){
    pause()
    if(Number.isFinite(t)) time.value=Math.min(duration,Math.max(0,t))
  }
  function run(stop=duration,slowRate?:number){
    pause()
    if(time.value>=stop)time.value=0
    playing.value=true
    slow.value=slowRate!==undefined
    let previous=performance.now()
    function step(now:number){
      const dt=(now-previous)/1000
      previous=now
      time.value=Math.min(stop,time.value+dt*(slowRate??speed.value))
      if(time.value>=stop)pause()
      else frame=requestAnimationFrame(step)
    }
    frame=requestAnimationFrame(step)
  }
  function inspect(start:number,end:number){
    seek(start)
    if(end>start)run(end,(end-start)/5)
  }
  onUnmounted(pause)
  return {time,playing,speed,slow,pause,seek,run,inspect}
}
