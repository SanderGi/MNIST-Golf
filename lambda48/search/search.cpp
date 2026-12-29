#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>
#include <cstdio>
using namespace std;
constexpr int B=64, L=4*B+1;
struct Histogram {
    float intercept[45][L], slope[45][L];
    float baseline[45];
    void add(int e,float x,float h){
        // add max(0,h-x*z) for z in [-2,2] relative to an arbitrary constant
        if(x<0){
            if(h<=x*2)return;
            if(h>=-x*2){baseline[e]-=x;return;}
            int b=int(h/x*B+2*B+.5f);
            b=min(4*B,max(0,b));
            intercept[e][b]+=h;slope[e][b]-=x;
        }else{
            if(h<=-x*2)return;
            baseline[e]-=x;
            if(h>=x*2)return;
            int b=int(h/x*B+2*B+.5f);
            b=min(4*B,max(0,b));
            intercept[e][b]-=h;slope[e][b]+=x;
        }
    }
    void finalize(){
        for(int e=0;e<45;e++){
            float val=0,d=baseline[e];
            for(int j=0;j<L;j++){
                val+=intercept[e][j];d+=slope[e][j];
                intercept[e][j]=val;slope[e][j]=d;
            }
        }
    }
};
extern "C" void anneal(int n,int D,int count,const float *X,const int*y,const float*A,int *ids,
        int passes,int seed,float t0,float t1,float m0,float m1,int samples,int *history){
    vector<float>s(n*10), diff(45*count);
    vector<int> ix(n),order(D),bins(45*count);
    mt19937 gen(seed);
    iota(order.begin(),order.end(),0);iota(ix.begin(),ix.end(),0);
    int edges[10][10]={};
    for(int a=1,e=0;a<10;a++)for(int b=0;b<a;b++,e++){
        edges[a][b]=edges[b][a]=e;
        for(int i=0;i<count;i++){
            float z=A[i*10+a]-A[i*10+b];diff[e*count+i]=z;
            bins[e*count+i]=max(0,min(4*B,int(z*B+2*B+.5f)));
        }
    }
    for(int r=0;r<n;r++)for(int i=0;i<D;i++)for(int c=0;c<10;c++)s[10*r+c]+=X[i*n+r]*A[10*ids[i]+c];
    vector<float> costs(count);
    for(int p=0;p<passes;p++){
        float f=(p+0.0f)/max(passes-1,1),temp=t0*pow(t1/t0,f),margin=m0*(1-f)+m1*f;
        int m=(p>=passes-3)?n:min(samples,n);
        shuffle(order.begin(),order.end(),gen);
        if(m<n)shuffle(ix.begin(),ix.end(),gen);
        for(int i:order){
            Histogram hist={};
            int old=ids[i];
            for(int q=0;q<m;q++){
                int r=m==n?q:ix[q],a=y[r];
                float x=X[i*n+r],base=s[10*r+a]-A[10*old+a]*x;
                for(int b=0;b<10;b++){
                    if(b==a)continue;
                    float h=margin-base+s[10*r+b]-A[10*old+b]*x;
                    if(h > -2*fabs(x))hist.add(edges[a][b],a>b?x:-x,h);
                }
            }
            hist.finalize();
            fill(costs.begin(),costs.end(),0);
            for(int e=0;e<45;e++)for(int j=0;j<count;j++){
                int k=bins[e*count+j];
                costs[j]+=hist.intercept[e][k]+hist.slope[e][k]*diff[e*count+j];
            }
            int best=0;
            if(p<passes-2){
                extreme_value_distribution<float> gumbel(0,1);
                for(int j=0;j<count;j++)costs[j]-=temp*m*gumbel(gen);
            }
            for(int j=1;j<count;j++)if(costs[j]<costs[best])best=j;
            if(best!=old){
                ids[i]=best;
                for(int r=0;r<n;r++){
                    float x=X[i*n+r];
                    for(int c=0;c<10;c++)s[10*r+c]+=x*(A[10*best+c]-A[10*old+c]);
                }
            }
        }
        copy(ids,ids+D,history+p*D);
    }
}
