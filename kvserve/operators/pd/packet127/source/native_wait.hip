#include <hip/hip_runtime.h>
#include <chrono>
#include <thread>
template<class F> int wait_ready(F query,unsigned timeout_ms){
 const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(timeout_ms);
 unsigned spins=0;
 for(;;){
  auto e=query();if(e==hipSuccess)return 0;if(e!=hipErrorNotReady)return int(e);
  __builtin_ia32_pause();
  if((++spins&255)==0){if(std::chrono::steady_clock::now()>=deadline)return -99;std::this_thread::yield();}
 }
}
extern "C" int codec_stream_wait(hipStream_t s,unsigned ms){return wait_ready([&]{return hipStreamQuery(s);},ms);}
extern "C" int codec_event_wait(hipEvent_t e,unsigned ms){return wait_ready([&]{return hipEventQuery(e);},ms);}
