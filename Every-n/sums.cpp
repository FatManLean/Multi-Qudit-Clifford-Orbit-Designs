// Exact block sums modulo primes below 2^50 (reconstructed in Python by the Chinese remainder theorem).
// t = sum_{r in [S]^6} c_r prod_f g_f(r),  g_f(r) = sum_{(A,B) in T} prod_{k=1..3} a_{f,r_k}(A_k) prod a_{f,r_{3+k}}(B_k)
// Computed as a matrix product: g_f = A^T B with A, B the row-wise products over slots 1-3 and 4-6.
// Build: g++ -O3 -march=native -ffp-contract=off -o sums sums.cpp      stdin/stdout: see verify.py
#include <cstdio>
#include <cmath>
#include <vector>
#include <cstdint>
#include <algorithm>
using namespace std; typedef double D; typedef long long L;
const int W=32;                      // lanes = primes
static D p[W],pi_[W];
static inline void mul(const D*__restrict a,const D*__restrict b,D*__restrict c){
  for(int i=0;i<W;i++){D h=a[i]*b[i],l=fma(a[i],b[i],-h),q=floor(h*pi_[i]),r=fma(-q,p[i],h)+l;r=r<0?r+p[i]:r;c[i]=r>=p[i]?r-p[i]:r;}}
static inline void add(D*__restrict a,const D*__restrict b){for(int i=0;i<W;i++){D r=a[i]+b[i];a[i]=r>=p[i]?r-p[i]:r;}}
int main(){int d,m,S,F,G; if(scanf("%d %d %d %d %d",&d,&m,&S,&F,&G)!=5)return 1;
  for(int i=0;i<W;i++){L x;if(scanf("%lld",&x)!=1)return 1;p[i]=(D)x;pi_[i]=1.0/p[i];}
  vector<int> c(S);for(int&x:c)if(scanf("%d",&x)!=1)return 1;
  vector<D> P((size_t)F*S*d*W);for(D&x:P){L y;if(scanf("%lld",&y)!=1)return 1;x=(D)y;}
  for(int T=0;T<m;T++){vector<int> row((size_t)d*d*6);for(int&x:row)if(scanf("%d",&x)!=1)return 1;
    vector<int> ix;ix.reserve((size_t)d*d*d*6);for(int w=0;w<d*d;w++)for(int s=0;s<d;s++)for(int k=0;k<6;k++)ix.push_back((row[w*6+k]+s)%d);
    size_t N=(size_t)d*d*d; int S3=S*S*S; size_t Z=(size_t)S3*S3*W;
    // For each row: A = products over slots 1-3, B = products over slots 4-6; g = sum over rows of A (x) B.
    auto kr=[&](const int*q,int f,D*A,D*B,D*s2){const D*v[6];for(int k=0;k<6;k++)v[k]=&P[((size_t)f*S*d)*W];
      auto at=[&](int k,int r){return v[k]+((size_t)r*d+q[k])*W;};
      for(int h=0;h<2;h++){D*X=h?B:A;for(int i=0;i<S;i++)for(int j=0;j<S;j++){mul(at(3*h,i),at(3*h+1,j),s2);for(int k=0;k<S;k++)mul(s2,at(3*h+2,k),X+((size_t)(i*S+j)*S+k)*W);}}};
    vector<vector<D>> g(F,vector<D>(Z,0.));
    for(int f=0;f<F;f++){
      #pragma omp parallel
      {vector<D> loc(Z,0.),A((size_t)S3*W),B((size_t)S3*W); alignas(64) D z[W],s2[W];
        #pragma omp for schedule(static)
        for(long a=0;a<(long)N;a++){kr(&ix[a*6],f,A.data(),B.data(),s2);
          for(int i=0;i<S3;i++)for(int j=0;j<S3;j++){mul(&A[(size_t)i*W],&B[(size_t)j*W],z);add(&loc[((size_t)i*S3+j)*W],z);}}
        #pragma omp critical
        for(size_t i=0;i<Z;i+=W)add(&g[f][i],&loc[i]);}}
    vector<int> c3(S3);for(int i=0;i<S;i++)for(int j=0;j<S;j++)for(int k=0;k<S;k++)c3[(i*S+j)*S+k]=c[i]*c[j]*c[k];
    vector<D> t(W,0.),gr(G?(size_t)F*S*d*W:0,0.);
    auto weight=[&](int skip,vector<D>&w){for(int i=0;i<S3;i++)for(int j=0;j<S3;j++){D*o=&w[((size_t)i*S3+j)*W];alignas(64) D z[W];for(int q=0;q<W;q++)o[q]=1;
        for(int f=0;f<F;f++)if(f!=skip){mul(o,&g[f][((size_t)i*S3+j)*W],z);for(int q=0;q<W;q++)o[q]=z[q];}
        if(c3[i]*c3[j]<0)for(int q=0;q<W;q++)o[q]=o[q]>0?p[q]-o[q]:0;}};
    vector<D> w(Z); weight(-1,w); for(size_t i=0;i<Z;i+=W)add(t.data(),&w[i]);
    if(G)for(int f=0;f<F;f++){weight(f,w);
      #pragma omp parallel
      {vector<D> loc((size_t)S*d*W,0.),A((size_t)S3*W),B((size_t)S3*W),X((size_t)S3*W),Y((size_t)S3*W); alignas(64) D z[W],s2[W],s3[W];
        #pragma omp for schedule(static)
        for(long a=0;a<(long)N;a++){const int*q=&ix[a*6];kr(q,f,A.data(),B.data(),s2);fill(X.begin(),X.end(),0.);fill(Y.begin(),Y.end(),0.);
          for(int i=0;i<S3;i++)for(int j=0;j<S3;j++){const D*o=&w[((size_t)i*S3+j)*W];mul(o,&B[(size_t)j*W],z);add(&X[(size_t)i*W],z);mul(o,&A[(size_t)i*W],z);add(&Y[(size_t)j*W],z);}
          for(int h=0;h<2;h++){const D*U=h?Y.data():X.data();auto at=[&](int k,int r){return &P[(((size_t)f*S+r)*d+q[3*h+k])*W];};
            for(int i=0;i<S;i++)for(int j=0;j<S;j++)for(int k=0;k<S;k++){const D*u=U+((size_t)(i*S+j)*S+k)*W;
              mul(u,at(0,i),s2);mul(s2,at(1,j),z);add(&loc[((size_t)k*d+q[3*h+2])*W],z);mul(s2,at(2,k),z);add(&loc[((size_t)j*d+q[3*h+1])*W],z);
              mul(u,at(1,j),s2);mul(s2,at(2,k),s3);add(&loc[((size_t)i*d+q[3*h])*W],s3);}}}
        #pragma omp critical
        for(size_t y=0;y<(size_t)S*d;y++)add(&gr[((size_t)f*S*d+y)*W],&loc[y*W]);}}
    for(int i=0;i<W;i++)printf("%lld ",(L)t[i]);
    for(D z:gr)printf("%lld ",(L)z);
    putchar('\n');}
}
