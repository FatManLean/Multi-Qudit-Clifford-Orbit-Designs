// Brute force: Phi3 = average of |<z|U|z>|^6 over the WHOLE projective two-qudit Clifford group.
// Enumerates Sp(4,p) by BFS on generators acting on 4x4 matrices, carrying the state vector along.
// p=5: |Sp(4,5)| = 9,360,000 times 625 displacements.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#include <stdint.h>
#define P 5
#define D 25
typedef float complex C;
static double complex w[P];
typedef struct { uint8_t m[16]; } M;
static uint64_t key(const uint8_t*m){uint64_t k=0;for(int i=0;i<16;i++)k=k*P+m[i];return k;}
#define HS (1u<<25)
static uint64_t *H; 
static int ins(uint64_t k){uint64_t h=(k*0x9E3779B97F4A7C15ull)>>39; k++; while(H[h]){if(H[h]==k)return 0; h=(h+1)&(HS-1);} H[h]=k; return 1;}
static double complex g[6][D][D]; static uint8_t S[6][16]; static int ng=0;
static double complex X[2][D][D],Z[2][D][D];
static void mul(double complex a[D][D],double complex b[D][D],double complex c[D][D]){static double complex t[D][D];for(int i=0;i<D;i++)for(int j=0;j<D;j++){double complex s=0;for(int k=0;k<D;k++)s+=a[i][k]*b[k][j];t[i][j]=s;}memcpy(c,t,sizeof t);}
static void dag(double complex a[D][D],double complex b[D][D]){for(int i=0;i<D;i++)for(int j=0;j<D;j++)b[i][j]=conj(a[j][i]);}
static void label(double complex T[D][D],int*l){for(int a=0;a<P;a++)for(int b=0;b<P;b++)for(int c=0;c<P;c++)for(int d=0;d<P;d++){double complex s=0;for(int x=0;x<P;x++)for(int y=0;y<P;y++){int to=((x+a)%P)*P+(y+b)%P;s+=conj(w[(c*x+d*y)%P])*T[to][x*P+y];}if(cabs(s)>D-1e-6){l[0]=a;l[1]=b;l[2]=c;l[3]=d;return;}}printf("not clifford\n");exit(1);}
static void addgen(double complex U[D][D]){static double complex Ud[D][D],T[D][D];memcpy(g[ng],U,sizeof g[ng]);dag(U,Ud);for(int j=0;j<4;j++){mul(U,j<2?X[j]:Z[j-2],T);mul(T,Ud,T);int l[4];label(T,l);for(int i=0;i<4;i++)S[ng][4*i+j]=l[i];}ng++;}
int main(int argc,char**argv){
  double u=atof(argv[1]); int kind=atoi(argv[2]);
  for(int k=0;k<P;k++)w[k]=cexp(2*M_PI*I*k/P);
  for(int x=0;x<P;x++)for(int y=0;y<P;y++){X[0][((x+1)%P)*P+y][x*P+y]=1;X[1][x*P+(y+1)%P][x*P+y]=1;Z[0][x*P+y][x*P+y]=w[x];Z[1][x*P+y][x*P+y]=w[y];}
  static double complex U[D][D];
  memset(U,0,sizeof U);for(int x=0;x<P;x++)for(int k=0;k<P;k++)for(int y=0;y<P;y++)U[k*P+y][x*P+y]=w[x*k%P]/sqrt(P);addgen(U);
  memset(U,0,sizeof U);for(int y=0;y<P;y++)for(int k=0;k<P;k++)for(int x=0;x<P;x++)U[x*P+k][x*P+y]=w[y*k%P]/sqrt(P);addgen(U);
  memset(U,0,sizeof U);for(int x=0;x<P;x++)for(int y=0;y<P;y++)U[x*P+y][x*P+y]=w[(x*x*3)%P];addgen(U);
  memset(U,0,sizeof U);for(int x=0;x<P;x++)for(int y=0;y<P;y++)U[x*P+y][x*P+y]=w[(y*y*3)%P];addgen(U);
  memset(U,0,sizeof U);for(int x=0;x<P;x++)for(int y=0;y<P;y++)U[x*P+(x+y)%P][x*P+y]=1;addgen(U);
  double complex z[D];
  for(int x=0;x<P;x++)for(int y=0;y<P;y++){int e=kind==0?(x*x*y)%P:(x*x*x+y*y*y)%P; z[x*P+y]=I*sqrt(u/D)*w[e];}
  z[0]+=sqrt(1-u);
  size_t N=9360000; M*Q=malloc(N*sizeof(M)); C*V=malloc(N*D*sizeof(C)); H=calloc(HS,8);
  size_t n=0; memset(Q[0].m,0,16);for(int i=0;i<4;i++)Q[0].m[5*i]=1; for(int i=0;i<D;i++)V[i]=z[i]; ins(key(Q[0].m)); n=1;
  for(size_t q=0;q<n;q++)for(int t=0;t<ng;t++){M r;for(int i=0;i<4;i++)for(int j=0;j<4;j++){int s=0;for(int k=0;k<4;k++)s+=S[t][4*i+k]*Q[q].m[4*k+j];r.m[4*i+j]=s%P;}
    if(ins(key(r.m))){if(n>=N){printf("too many\n");return 1;}Q[n]=r;C*a=V+q*D,*b=V+n*D;for(int i=0;i<D;i++){double complex s=0;for(int k=0;k<D;k++)if(g[t][i][k]!=0)s+=g[t][i][k]*a[k];b[i]=s;}n++;}}
  double tot=0,tot4=0,mx=0; long long cnt=0; size_t ident=0;
  C wf[P];for(int k=0;k<P;k++)wf[k]=w[k]; C zc[D];for(int i=0;i<D;i++)zc[i]=conj(z[i]);
  for(size_t q=0;q<n;q++){C*b=V+q*D;double s6=0,s4=0;for(int a1=0;a1<P;a1++)for(int a2=0;a2<P;a2++){C v[P][P];for(int x=0;x<P;x++)for(int y=0;y<P;y++)v[x][y]=zc[((x+a1)%P)*P+(y+a2)%P]*b[x*P+y];
      C h[P][P];for(int x=0;x<P;x++)for(int k=0;k<P;k++){C s=0;for(int y=0;y<P;y++)s+=v[x][y]*wf[y*k%P];h[x][k]=s;}
      for(int k=0;k<P;k++)for(int l=0;l<P;l++){C s=0;for(int x=0;x<P;x++)s+=h[x][k]*wf[x*l%P];float m=crealf(s)*crealf(s)+cimagf(s)*cimagf(s);s4+=(double)m*m;s6+=(double)m*m*m;if(!(q==0&&a1==0&&a2==0&&k==0&&l==0)&&m>mx)mx=m;}}
    tot+=s6;tot4+=s4;cnt+=625;}
  double f3=tot/cnt,f2=tot4/cnt,h3=6.0/(25.*26*27),h2=2.0/(25.*26);
  printf("|Sp|=%zu elements=%lld  Phi3=%.10e Haar=%.10e rel.err=%.2e | Phi2 rel.err=%.2e | largest other overlap=%.4f\n",n,cnt,f3,h3,fabs(f3-h3)/h3,fabs(f2-h2)/h2,sqrt(mx));
}
