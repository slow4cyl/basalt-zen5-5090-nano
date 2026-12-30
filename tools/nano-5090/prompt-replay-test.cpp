// Standalone checks for the deployed CPU selection rule and the real grouped CUDA object.
// No weights, model, or request files. Run on an exclusive SM120 card.
#include "models/mistral5/prompt_mixed.hpp"
#include "models/mistral5/prompt_cpu_plan.hpp"
#include "kernels/cpu/sectors/planes.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <numeric>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <cstdint>
using namespace basalt::models::mistral5;
namespace sc = basalt::kernels::cpu::sectors;
using byte = uint8_t;
using ptr = unsigned long long;
constexpr int rows=2048, pairs=rows*10, F=4096, E=512, L=768;
constexpr size_t actcap=size_t(rows)*(L+L/32), bytes=size_t(pairs)*(F+F/32);
static_assert(PromptReplay::rows==128 && kHostRows==128 && sc::kPlane==1671168);
#define check(v) do { if(!(v)) throw std::runtime_error(std::to_string(__LINE__)+" "#v); }while(0)
void ck(cudaError_t e){if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}
template<typename T> struct Buf {
 T* d=nullptr; size_t n=0;
 explicit Buf(size_t m=1):n(m){ck(cudaMalloc((void**)&d,n*sizeof(T)));clear();}
 ~Buf(){if(d)cudaFree(d);}
 Buf(const Buf&)=delete;Buf& operator=(const Buf&)=delete;
 void clear(int v=0){ck(cudaMemset(d,v,n*sizeof(T)));}
 void write(const T* a){ck(cudaMemcpy(d,a,n*sizeof(T),cudaMemcpyHostToDevice));}
 void read(T* a)const{ck(cudaMemcpy(a,d,n*sizeof(T),cudaMemcpyDeviceToHost));}
};
struct Trial {
 Buf<int32_t> db{513},dt{pairs},dp{1026}; Buf<PromptCuts> dc; Buf<PromptReplayScratch> ds;
 PromptCuts cut{};
 std::unique_ptr<PromptReplayScratch> scratch=std::make_unique<PromptReplayScratch>();
 PromptReplay p{}; PromptSet late,selected;
 std::array<int32_t,513> b{}; std::array<int32_t,pairs> tokens{};
 std::mt19937 r{108325956};
 int n=0,ng=0,checks=0,empty=0,full=0,maxcount=0,compared=0,refused=0;
 Trial(){
  prompt_cuts(dc.d,16.0f,nullptr); ck(cudaGetLastError()); dc.read(&cut);
  check(std::is_sorted(cut.scale,cut.scale+128));
  for(int k=0;k<128;++k)check(std::is_sorted(cut.value[k],cut.value[k]+128));
  for(int j=0;j<pairs;++j) tokens[j]=(j*997+467)%rows;
  dt.write(tokens.data()); p.cuts=dc.d;
 }
 void plan(int singles,int doubles,int workers,int density,bool shuffle,bool tail=false){
  check(singles+doubles<=480);
  std::array<int32_t,E> cnt{};
  int rest=pairs-singles-2*doubles;
  int free=E-singles-doubles;
  for(int e=0;e<E;++e)cnt[e]=e<singles?1:e<singles+doubles?2:rest/free+int(e-(singles+doubles)<rest%free);
  if(shuffle)std::shuffle(cnt.begin(),cnt.end(),r);
  if(tail)std::rotate(cnt.begin(),cnt.begin()+singles+doubles,cnt.end());
  p.workers=workers;
  late.reset();
  for(int j=0;j<16;++j)p.late[j]=0;
  for(int e=0;e<E;++e){
   b[e+1]=b[e]+cnt[e];
   if(int(r()%512)<density){late.set(e);p.late[e>>5]|=1u<<(e&31);}
  }
  check(b[512]==pairs);
  selected=prompt_cpu_plan(b.data(),late,workers);
  db.write(b.data());dp.clear(0xaa);
  prompt_replay_plan(p,db.d,dt.d,dp.d,ds.d,nullptr);ck(cudaGetLastError());
  std::array<int32_t,1026> got{};dp.read(got.data());
  ck(cudaMemcpy(scratch.get(),ds.d,offsetof(PromptReplayScratch,up),cudaMemcpyDeviceToHost));
  n=ng=0;
  for(int e=0;e<E;++e){
   check(scratch->rejected[e]==0);
   check(got[e]==n && got[513+e]==ng);
   if(!selected[e])continue;
   ++ng;
   for(int j=b[e];j<b[e+1];++j){
    check(n<128 && scratch->original[n]==j && scratch->expert[n]==e && scratch->token[n]==tokens[j]);++n;
   }
  }
  check(got[512]==n && got[1025]==ng); ++checks; empty+=n==0;full+=n==128;
  maxcount=std::max(maxcount,n);
 }
 void planes(bool sectors,int scenario);
};
// Codes and scales are checked using sorted device threshold tables and an
// independent host upper_bound. Every disabled or unselected byte stays 0xA5.
void Trial::planes(bool sectors,int scenario){
 // 64 two-row groups, beginning at different offsets in expert space.
 plan(0,64,32,512,false,(scenario%2)!=0);check(ng==64 && n==128);
 Buf<byte> good(sc::kPlane),bad(sc::kPlane),act(actcap),h(bytes);
 Buf<ptr> u(E),d(E);
 good.clear(127); bad.clear(127);
 std::vector<ptr> up(E,(ptr)good.d),down(up);
 std::vector<byte> x(actcap,0x30), expected(bytes,0xa5);
 std::fill(x.begin()+rows*L,x.end(),127); h.clear(0xa5);
 std::array<int,E> rejected{};
 std::array<bool,rows> taken{};
 auto loc=[](const uint32_t* a,uint32_t k){return unsigned(std::upper_bound(a,a+128,k)-a-1);};
 auto weight=[&](int row,int col,bool second,byte pow){
  auto* q=bad.d;
  if(second && sectors) q+=sc::stripe(bad.d,row,col)-bad.d+(col>>1)*64+(row&63);
  else q+=size_t(row*(second?128:24)+col)*17;
  ck(cudaMemcpy(q,&pow,1,cudaMemcpyHostToDevice));
 };
 const int special=sectors?127:64;
 int winner=scratch->expert[special];
 for(int i=0;i<n;++i){
  const int t=scratch->token[i];
  check(!taken[t]); taken[t]=true;
  for(int j=0;j<F;++j){
   float v=float(int(r()%32000)-10000)/2033.f;
   if(scenario==1 && (j%32)<3) {
    uint32_t base=cut.scale[112+(j/32)%15];
    v=std::bit_cast<float>(base+(j%32)-1u);
   }else if(scenario==2 && (j%32)<3) {
    uint32_t base=cut.value[123][1+j/32%125];
    v=std::bit_cast<float>(base+(j%32)-1u);
   }
   scratch->up[i][j]=v;
  }
  if(i==special){
   auto& v=scratch->up[i];
   if(scenario==3)v[17]=std::numeric_limits<float>::infinity();
   if(scenario==4)v[29]=std::numeric_limits<float>::quiet_NaN();
   if(scenario==5)v[1]=-std::numeric_limits<float>::infinity();
   if(scenario==6)x[t*L+33]=0xff;
   if(scenario==7)x[t*L+L-1]=127;
   if(scenario==8)x[rows*L+t*24+23]=0;
   if(scenario==9)x[rows*L+t*24]=255;
   if(scenario>=3&&scenario<=9)rejected[winner]=1;
   if(scenario==10){
    std::fill_n(x.data()+t*L+736,32,128);
    x[rows*L+t*24+23]=0; // negative zero may omit a block
    std::fill_n(v,F,-0.0f);
   }
  }
 }
 if(scenario>=11&&scenario<=16){
  const byte powers[]={0,255,10,11,227,228};
  up[winner]=(ptr)bad.d;
  weight(4095,23,false,powers[scenario-11]);
  rejected[winner]=(scenario!=14&&scenario!=15);
 }
 if(scenario>=17&&scenario<=24){
  int row=std::array<int,4>{0,63,64,767}[(scenario-17)%4];
  int col=std::array<int,4>{0,1,126,127}[(scenario-17)%4];
  down[winner]=(ptr)bad.d;
  weight(row,col,true,(scenario%2)?0:255);
  for(int i=0;i<n;++i)if(scratch->expert[i]==winner){
   float value=(scenario>=21||i!=special)?-1.0f:3.5f;
   std::fill_n(scratch->up[i]+32*col,32,value);
  }
  rejected[winner]=scenario<21;
 }
 u.write(up.data());d.write(down.data());act.write(x.data());ds.write(scratch.get());
 prompt_replay_apply(p,dp.d,ds.d,u.d,d.d,sectors,act.d,rows,h.d,nullptr);
 ck(cudaGetLastError());
 ds.read(scratch.get());
 for(int e=0;e<E;++e)check(scratch->rejected[e]==rejected[e]);
 for(int i=0;i<n;++i){
  const int orig=scratch->original[i];
  if(rejected[scratch->expert[i]]){++refused;continue;}
  for(int k=0;k<128;++k){
   std::array<uint32_t,32> v{};
   for(int j=0;j<32;++j) v[j]=std::bit_cast<uint32_t>(std::max(0.0f,scratch->up[i][32*k+j]));
   const auto scale=loc(cut.scale,*std::max_element(v.begin(),v.end()));
   check(scale<128);
   expected[pairs*F+orig*128+k]=byte(scale);
   for(int j=0;j<32;++j){
    const auto code=loc(cut.value[scale],v[j]);check(code<127);
    expected[orig*F+k*32+j]=byte(code);
   }
  }
  ++compared;
 }
 std::vector<byte> got(bytes);h.read(got.data());check(expected==got);
}
int main(int argc,char**argv){
 try{
  check(argc==1||(argc==2&&std::string(argv[1])=="--quick"));
  const bool quick=argc==2;
  int dev=0;cudaDeviceProp prop{};ck(cudaGetDevice(&dev));ck(cudaGetDeviceProperties(&prop,dev));
  check(prop.major==12&&prop.minor==0);
  {
   Trial a;
   for(int w:{2,3,8,15,16,23,32}){
    for(int one:{0,1,7,8,15,16,17,31,32,63,64,111,112,119,120,126,127,128,129,191,255}){
     for(int two:{0,1,7,8,63,64,100})a.plan(one,two,w,512,(one&1)!=0);
    }
   }
   for(int j=0;j<(quick?32:4096);++j){
    const int n1=a.r()%321;
    a.plan(n1,a.r()%(481-n1),2+a.r()%31,a.r()%513,true);
   }
   for(bool s:{false,true})
    for(int t=0;t<25;++t)if(!quick || t==0 || t==4 || t==14 || t==20 || t==24)a.planes(s,t);
   check(a.empty && a.full && a.maxcount==128);
   ck(cudaDeviceSynchronize());
   std::printf("PASS plans=%d empty=%d full=%d max=%d accepted=%d refused=%d compared_hidden_bytes=%zu\n",
     a.checks,a.empty,a.full,a.maxcount,a.compared,a.refused,(a.compared+a.refused)/128*bytes);
  }
  ck(cudaDeviceReset());
  return 0;
 }catch(std::exception& e){
  std::fprintf(stderr,"FAIL %s\n",e.what());return 1;
 }
}
