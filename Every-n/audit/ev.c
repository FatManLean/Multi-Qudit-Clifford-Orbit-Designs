#include <complex.h>
#include <string.h>
typedef double complex C;
/* t=sum z[A1]z[A2]z[A3]conj(z[B1]z[B2]z[B3]); u=dt/dzbar, v=dt/dz ; tables a: m rows of 6 single-particle indices, n=2 */
void ev(int m,const int*a,int d,const C*z,C*t,C*u,C*v){
  int D=d*d; C s=0; C U[4000]={0},V[4000]={0};
  static __thread C zc[4000]; for(int i=0;i<D;i++)zc[i]=conj(z[i]);
  for(int i=0;i<m;i++){const int*x=a+6*i;
    for(int j=0;j<m;j++){const int*y=a+6*j;
      int A=x[0]*d+y[0],B=x[1]*d+y[1],E=x[2]*d+y[2],F=x[3]*d+y[3],G=x[4]*d+y[4],H=x[5]*d+y[5];
      C ab=z[A]*z[B],in=ab*z[E],fg=zc[F]*zc[G],o=fg*zc[H];
      s+=in*o; U[H]+=in*fg; U[F]+=in*zc[G]*zc[H]; U[G]+=in*zc[F]*zc[H];
      V[E]+=o*ab; V[A]+=o*z[B]*z[E]; V[B]+=o*z[A]*z[E];
    }}
  *t=s; memcpy(u,U,D*sizeof(C)); memcpy(v,V,D*sizeof(C));
}
