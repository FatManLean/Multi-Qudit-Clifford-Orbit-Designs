#include <vector>
#include <cstring>
#include <cmath>
using namespace std;
// one factor, one test: g = sum_r A^T B ; or gradient with weights w
static const int BL=128;
extern "C" void gmat(int N,const int*ix,int d,int S,const double*a,double*g){ int S3=S*S*S; memset(g,0,sizeof(double)*S3*S3); vector<double> A(S3*BL),B(S3*BL); double p[6][8][BL];
  for(int r0=0;r0<N;r0+=BL){int n=min(BL,N-r0); for(int k=0;k<6;k++)for(int s=0;s<S;s++)for(int r=0;r<n;r++)p[k][s][r]=a[s*d+ix[(r0+r)*6+k]];
    for(int h=0;h<2;h++){double*Q=h?B.data():A.data(); for(int i=0;i<S;i++)for(int j=0;j<S;j++){double t[BL];for(int r=0;r<n;r++)t[r]=p[3*h][i][r]*p[3*h+1][j][r]; for(int k=0;k<S;k++){double*q=Q+((i*S+j)*S+k)*BL;for(int r=0;r<n;r++)q[r]=t[r]*p[3*h+2][k][r];}}}
    for(int i=0;i<S3;i++){const double*x=&A[i*BL]; int j=0; for(;j+4<=S3;j+=4){const double*y0=&B[j*BL],*y1=y0+BL,*y2=y1+BL,*y3=y2+BL;double s0=0,s1=0,s2=0,s3=0;
        #pragma GCC ivdep
        for(int r=0;r<n;r++){s0+=x[r]*y0[r];s1+=x[r]*y1[r];s2+=x[r]*y2[r];s3+=x[r]*y3[r];} g[i*S3+j]+=s0;g[i*S3+j+1]+=s1;g[i*S3+j+2]+=s2;g[i*S3+j+3]+=s3;}
      for(;j<S3;j++){const double*y=&B[j*BL];double s=0;for(int r=0;r<n;r++)s+=x[r]*y[r];g[i*S3+j]+=s;}}}}
extern "C" void ggrad(int N,const int*ix,int d,int S,const double*a,const double*w,double*gr){ int S3=S*S*S; memset(gr,0,sizeof(double)*S*d); vector<double> A(S3*BL),B(S3*BL),X(S3*BL),Y(S3*BL); double p[6][8][BL];
  for(int r0=0;r0<N;r0+=BL){int n=min(BL,N-r0); for(int k=0;k<6;k++)for(int s=0;s<S;s++)for(int r=0;r<n;r++)p[k][s][r]=a[s*d+ix[(r0+r)*6+k]];
    for(int h=0;h<2;h++){double*Q=h?B.data():A.data(); for(int i=0;i<S;i++)for(int j=0;j<S;j++){double t[BL];for(int r=0;r<n;r++)t[r]=p[3*h][i][r]*p[3*h+1][j][r]; for(int k=0;k<S;k++){double*q=Q+((i*S+j)*S+k)*BL;for(int r=0;r<n;r++)q[r]=t[r]*p[3*h+2][k][r];}}}
    memset(X.data(),0,sizeof(double)*S3*BL); memset(Y.data(),0,sizeof(double)*S3*BL);
    for(int i=0;i<S3;i++){double*x=&X[i*BL];const double*ai=&A[i*BL]; for(int j=0;j<S3;j++){double c=w[i*S3+j];const double*b=&B[j*BL];double*y=&Y[j*BL];
        #pragma GCC ivdep
        for(int r=0;r<n;r++){x[r]+=c*b[r];y[r]+=c*ai[r];}}}
    for(int h=0;h<2;h++){const double*Z=h?Y.data():X.data(); double G[3][8][BL];memset(G,0,sizeof(G));
      for(int i=0;i<S;i++)for(int j=0;j<S;j++)for(int k=0;k<S;k++){const double*z=Z+((i*S+j)*S+k)*BL,*p0=p[3*h][i],*p1=p[3*h+1][j],*p2=p[3*h+2][k];double*g0=G[0][i],*g1=G[1][j],*g2=G[2][k];
        #pragma GCC ivdep
        for(int r=0;r<n;r++){g0[r]+=z[r]*p1[r]*p2[r];g1[r]+=z[r]*p0[r]*p2[r];g2[r]+=z[r]*p0[r]*p1[r];}}
      for(int k=0;k<3;k++)for(int s=0;s<S;s++)for(int r=0;r<n;r++)gr[s*d+ix[(r0+r)*6+3*h+k]]+=G[k][s][r];}}}
extern "C" void gmatf(int N,const int*ix,int d,int S,const double*a,double*g){ int S3=S*S*S; memset(g,0,sizeof(double)*S3*S3); vector<float> A(S3*BL),B(S3*BL); float p[6][8][BL];
  for(int r0=0;r0<N;r0+=BL){int n=min(BL,N-r0); for(int k=0;k<6;k++)for(int s=0;s<S;s++)for(int r=0;r<n;r++)p[k][s][r]=a[s*d+ix[(r0+r)*6+k]];
    for(int h=0;h<2;h++){float*Q=h?B.data():A.data(); for(int i=0;i<S;i++)for(int j=0;j<S;j++){float t[BL];for(int r=0;r<n;r++)t[r]=p[3*h][i][r]*p[3*h+1][j][r]; for(int k=0;k<S;k++){float*q=Q+((i*S+j)*S+k)*BL;for(int r=0;r<n;r++)q[r]=t[r]*p[3*h+2][k][r];}}}
    for(int i=0;i<S3;i++){const float*x=&A[i*BL]; int j=0; for(;j+4<=S3;j+=4){const float*y0=&B[j*BL],*y1=y0+BL,*y2=y1+BL,*y3=y2+BL;float s0=0,s1=0,s2=0,s3=0;
        #pragma GCC ivdep
        for(int r=0;r<n;r++){s0+=x[r]*y0[r];s1+=x[r]*y1[r];s2+=x[r]*y2[r];s3+=x[r]*y3[r];} g[i*S3+j]+=s0;g[i*S3+j+1]+=s1;g[i*S3+j+2]+=s2;g[i*S3+j+3]+=s3;}
      for(;j<S3;j++){const float*y=&B[j*BL];float s=0;for(int r=0;r<n;r++)s+=x[r]*y[r];g[i*S3+j]+=s;}}}}
extern "C" void ggradf(int N,const int*ix,int d,int S,const double*a,const double*w,double*gr){ int S3=S*S*S; memset(gr,0,sizeof(double)*S*d); vector<float> A(S3*BL),B(S3*BL),X(S3*BL),Y(S3*BL); float p[6][8][BL];
  for(int r0=0;r0<N;r0+=BL){int n=min(BL,N-r0); for(int k=0;k<6;k++)for(int s=0;s<S;s++)for(int r=0;r<n;r++)p[k][s][r]=a[s*d+ix[(r0+r)*6+k]];
    for(int h=0;h<2;h++){float*Q=h?B.data():A.data(); for(int i=0;i<S;i++)for(int j=0;j<S;j++){float t[BL];for(int r=0;r<n;r++)t[r]=p[3*h][i][r]*p[3*h+1][j][r]; for(int k=0;k<S;k++){float*q=Q+((i*S+j)*S+k)*BL;for(int r=0;r<n;r++)q[r]=t[r]*p[3*h+2][k][r];}}}
    memset(X.data(),0,sizeof(float)*S3*BL); memset(Y.data(),0,sizeof(float)*S3*BL);
    for(int i=0;i<S3;i++){float*x=&X[i*BL];const float*ai=&A[i*BL]; for(int j=0;j<S3;j++){float c=w[i*S3+j];const float*b=&B[j*BL];float*y=&Y[j*BL];
        #pragma GCC ivdep
        for(int r=0;r<n;r++){x[r]+=c*b[r];y[r]+=c*ai[r];}}}
    for(int h=0;h<2;h++){const float*Z=h?Y.data():X.data(); float G[3][8][BL];memset(G,0,sizeof(G));
      for(int i=0;i<S;i++)for(int j=0;j<S;j++)for(int k=0;k<S;k++){const float*z=Z+((i*S+j)*S+k)*BL,*p0=p[3*h][i],*p1=p[3*h+1][j],*p2=p[3*h+2][k];float*g0=G[0][i],*g1=G[1][j],*g2=G[2][k];
        #pragma GCC ivdep
        for(int r=0;r<n;r++){g0[r]+=z[r]*p1[r]*p2[r];g1[r]+=z[r]*p0[r]*p2[r];g2[r]+=z[r]*p0[r]*p1[r];}}
      for(int k=0;k<3;k++)for(int s=0;s<S;s++)for(int r=0;r<n;r++)gr[s*d+ix[(r0+r)*6+3*h+k]]+=G[k][s][r];}}}
