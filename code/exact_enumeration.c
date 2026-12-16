#include <stdio.h>
#include <stdlib.h>
#include <string.h>
// Exact enumeration of all 12! label orders. cost*sumW = sum over prefix cuts.
static int Ws[12][12]; static long long cutw[4096];
static long long canon, best=1LL<<60, cnt_lt=0, cnt_le=0, total=0; static int bestord[12], cur[12];
static long long nbest=0; static double sumc=0;
static void rec(int depth,int mask,long long acc){
  if(depth==12){ total++; sumc+=acc; if(acc<canon)cnt_lt++; if(acc<=canon)cnt_le++; if(acc<best){best=acc;nbest=1;memcpy(bestord,cur,sizeof cur);} else if(acc==best)nbest++; return; }
  for(int v=0;v<12;v++) if(!(mask>>v&1)){ int m=mask|1<<v; cur[depth]=v; rec(depth+1,m,acc+cutw[m]); }
}
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"r"); int W[12][12]; long long S=0;
  for(int i=0;i<12;i++)for(int j=0;j<12;j++){ if(fscanf(f,"%d",&W[i][j])!=1)return 1; S+=W[i][j]; }
  for(int i=0;i<12;i++)for(int j=0;j<12;j++)Ws[i][j]=W[i][j]+W[j][i];
  for(int m=0;m<4096;m++){ long long c=0; for(int i=0;i<12;i++) if(m>>i&1) for(int j=0;j<12;j++) if(!(m>>j&1)) c+=Ws[i][j]; cutw[m]=c; }
  canon=0; { int m=0; for(int k=0;k<12;k++){ m|=1<<k; canon+=cutw[m]; } }
  rec(0,0,0);
  printf("sumW=%lld canonical=%lld (%.6f) total=%lld strictly_lower=%lld lower_or_equal=%lld best=%lld (%.6f) n_best=%lld mean=%.6f\n",S,canon,(double)canon/S,total,cnt_lt,cnt_le,best,(double)best/S,nbest,sumc/total/S);
  printf("best order:"); for(int k=0;k<12;k++)printf(" %d",bestord[k]+1); printf("\n");
  return 0;
}
