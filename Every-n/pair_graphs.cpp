// Sums over the contraction graphs of the Taylor coefficients (Section 10 of Every-n.pdf).
// Every number here is a nonnegative double and only +, *, /, sqrt and min are used, so relative rounding errors stay below about
// (number of additions) * 2^-53; the caller rounds inputs up and inflates the result by 1e-6.
// Tables, per type t: Fr[t][mode] norm of the vertex tensor; L[t][a][idx] norm of the flattening "a earlier slots | rest";
// F[mode][t][code] squared norm of the block with pair groups code (base 3: 0 order-2 sector, 1 other charge-0 sectors, 2 charge +-2);
// O[t][code][inmask][idx] squared norm of the flattening "pairs in inmask | other pairs" of that block.
// idx: 0 index edge on the earlier side, 1 on the later side, 2 no index edge.  mode: 0 summed over the class, 1 one unit form.
#include <vector>
#include <cmath>
#include <cstring>
#include <map>
#include <array>
#include <algorithm>
using namespace std;
typedef signed char Mat[14][14];
struct Tab{int nt; const double *F,*O,*L,*Fr;};
struct Gr{int V,copies; int typ[14],deg[14],part[14];};
static const double INF=1e300;
static double fac(int n){double r=1;for(int i=2;i<=n;i++)r*=i;return r;}
static bool twoconnected(int V,const Mat M){int adj[14];for(int i=0;i<V;i++){adj[i]=0;for(int j=0;j<V;j++)if(M[i][j])adj[i]|=1<<j;}
  for(int d=-1;d<V;d++){int all=(1<<V)-1;if(d>=0)all&=~(1<<d);int s=all&-all,seen=s,fr=s;while(fr){int v=__builtin_ctz(fr);fr&=fr-1;int nw=adj[v]&all&~seen;seen|=nw;fr|=nw;}if(seen!=all)return false;}return true;}
// best st-order, bounds by the number a of earlier edges only
static double best_plain(const Gr&g,const Tab&T,const Mat M){int V=g.V,full=(1<<V)-1,mode=g.copies==2?0:1; vector<double> D(full+1,INF); double sF[14];
  for(int v=0;v<V;v++){sF[v]=T.Fr[g.typ[v]*2+mode];D[1<<v]=sF[v];} double best=INF;
  for(int m=1;m<full;m++){double d=D[m];if(d>=best)continue;for(int v=0;v<V;v++)if(!(m>>v&1)){int a=0;for(int j=0;j<V;j++)if(m>>j&1)a+=M[v][j];if(!a)continue;int nm=m|1<<v;
      if(nm==full){best=min(best,d*sF[v]);continue;}if(a==g.deg[v])continue;int idx=g.copies==1?2:((m>>g.part[v]&1)?0:1);double y=d*T.L[(g.typ[v]*7+a)*3+idx];if(y<D[nm])D[nm]=y;}}
  return best;}
// graph with even multiplicities: resolve every pair of edges by group, best st-order for each assignment, sum over assignments
static double sum_pairs(const Gr&g,const Tab&T,const Mat M){int V=g.V,full=(1<<V)-1,mode=g.copies==2?0:1; vector<array<int,2>> e; for(int i=0;i<V;i++)for(int j=0;j<i;j++)for(int q=0;q<M[i][j]/2;q++)e.push_back({i,j});
  int E=e.size(); vector<vector<int>> inc(V),done(E); for(int i=0;i<E;i++){inc[e[i][0]].push_back(i);inc[e[i][1]].push_back(i);} for(int v=0;v<V;v++)done[*max_element(inc[v].begin(),inc[v].end())].push_back(v);
  static const int p3[3]={1,3,9}; vector<int> a(E,-1); int code[14]; vector<double> D(full+1); double tot=0; int i=0;
  while(i>=0){ if(++a[i]==3){a[i]=-1;i--;continue;} bool ok=true; for(int v:done[i]){int c=0;for(size_t j=0;j<inc[v].size();j++)c+=a[inc[v][j]]*p3[j];code[v]=c;if(T.F[(mode*T.nt+g.typ[v])*27+c]<=0){ok=false;break;}} if(!ok)continue; if(i<E-1){i++;continue;}
    double sF[14]; fill(D.begin(),D.end(),INF); for(int v=0;v<V;v++){sF[v]=sqrt(T.F[(mode*T.nt+g.typ[v])*27+code[v]]);D[1<<v]=sF[v];} double best=INF;
    for(int m=1;m<full;m++){double d=D[m];if(d>=best)continue;for(int v=0;v<V;v++)if(!(m>>v&1)){int im=0,b=inc[v].size();for(int j=0;j<b;j++){int o=e[inc[v][j]][0]==v?e[inc[v][j]][1]:e[inc[v][j]][0];if(m>>o&1)im|=1<<j;}if(!im)continue;int nm=m|1<<v;
        if(nm==full){best=min(best,d*sF[v]);continue;}if(im==(1<<b)-1)continue;int idx=g.copies==1?2:((m>>g.part[v]&1)?0:1);double y=d*sqrt(T.O[((g.typ[v]*27+code[v])*8+im)*3+idx]);if(y<D[nm])D[nm]=y;}}
    tot+=best;} // best is finite: a 2-connected graph has an st-order
  return tot;}
static Gr make(int k,int copies,const int*typ,const int*deg){Gr g;g.V=(k+1)*copies;g.copies=copies;for(int c=0;c<copies;c++)for(int i=0;i<=k;i++){int v=c*(k+1)+i;g.typ[v]=typ[i];g.deg[v]=deg[i];g.part[v]=copies==2?(1-c)*(k+1)+i:v;}return g;}
extern "C" double plain_one(int k,int copies,const int*typ,const int*deg,int nt,const double*L,const double*Fr,const signed char*m){Gr g=make(k,copies,typ,deg);Tab T{nt,0,0,L,Fr};Mat M;memset(M,0,sizeof M);for(int i=0;i<g.V;i++)for(int j=0;j<g.V;j++)M[i][j]=m[i*g.V+j];return best_plain(g,T,M);}
extern "C" double pairs_one(int k,int copies,const int*typ,const int*deg,int nt,const double*F,const double*O,const signed char*m){Gr g=make(k,copies,typ,deg);Tab T{nt,F,O,0,0};Mat M;memset(M,0,sizeof M);for(int i=0;i<g.V;i++)for(int j=0;j<g.V;j++)M[i][j]=m[i*g.V+j];return sum_pairs(g,T,M);}
// ---- full enumeration: all matchings of the free slots, grouped by multiplicity matrix
struct Enum{Gr g;Tab T;int k;Mat M;int left[14];double pf;double even=0,odd=0,cnt=0;map<vector<signed char>,double> cache;vector<vector<int>> perms;
  void leaf(double den){int k1=k+1;Mat Q;memcpy(Q,M,sizeof Q);for(int c=0;c<g.copies;c++)for(int i=1;i<k1;i++){Q[c*k1][c*k1+i]++;Q[c*k1+i][c*k1]++;}double w=pf/den;cnt+=w;if(!twoconnected(g.V,Q))return;bool ev=true;for(int i=0;i<g.V&&ev;i++)for(int j=0;j<i;j++)if(Q[i][j]&1){ev=false;break;}
    if(!ev){odd+=w*best_plain(g,T,Q);return;} vector<signed char> best;for(auto&p:perms){vector<signed char>s;for(int i=0;i<g.V;i++)for(int j=0;j<i;j++)s.push_back(Q[p[i]][p[j]]);if(best.empty()||s<best)best=s;}auto it=cache.find(best);double v;if(it!=cache.end())v=it->second;else{v=sum_pairs(g,T,Q);cache[best]=v;}even+=w*v;}
  void rec(int i,int j,double den){int V=g.V;if(i==V-1){if(!left[i])leaf(den);return;}if(j==V){if(!left[i])rec(i+1,i+2,den);return;}int hi=min(left[i],left[j]),later=0;for(int q=j+1;q<V;q++)later+=left[q];for(int x=max(0,left[i]-later);x<=hi;x++){M[i][j]=M[j][i]=x;left[i]-=x;left[j]-=x;rec(i,j+1,den*fac(x));left[i]+=x;left[j]+=x;}M[i][j]=M[j][i]=0;}};
extern "C" void enumerate_all(int k,int copies,const int*typ,const int*deg,int nt,const double*F,const double*O,const double*L,const double*Fr,double*out){Enum E;E.g=make(k,copies,typ,deg);E.T=Tab{nt,F,O,L,Fr};E.k=k;E.pf=1;memset(E.M,0,sizeof E.M);for(int v=0;v<E.g.V;v++){int i=v%(k+1);E.left[v]=i?deg[i]-1:deg[0]-k;E.pf*=fac(E.left[v]);}
  vector<int> q;for(int i=1;i<=k;i++)q.push_back(i);do{bool ok=true;for(int i=0;i<k;i++)if(typ[i+1]!=typ[q[i]])ok=false;if(!ok)continue;for(int s=0;s<copies;s++){vector<int>p(E.g.V);for(int c=0;c<copies;c++){int c2=(c+s)%copies;p[c*(k+1)]=c2*(k+1);for(int i=0;i<k;i++)p[c*(k+1)+i+1]=c2*(k+1)+q[i];}E.perms.push_back(p);}}while(next_permutation(q.begin(),q.end()));
  E.rec(0,1,1.0);out[0]=E.even;out[1]=E.odd;out[2]=E.cnt;}
// ---- one copy: internal matchings with g dangling slots, best order inside the copy (the other copy follows in the reversed order)
struct Half{int k,V;const int*typ,*deg;Tab T;int col,mode;Mat M;int left[14],u[14];double out[2][40];bool keep;struct C{array<int,8> g;double w;vector<signed char> m;};vector<C> ev;
  double best(){int full=(1<<V)-1;static thread_local double D[256];for(int i=0;i<=full;i++)D[i]=INF;for(int v=0;v<V;v++)D[1<<v]=T.Fr[typ[v]*2+mode];
    for(int m=1;m<full;m++){double d=D[m];if(d>=INF)continue;for(int v=0;v<V;v++)if(!(m>>v&1)){int a=0;for(int j=0;j<V;j++)if(m>>j&1)a+=M[v][j];if(!a)continue;double y=a==deg[v]?d:d*T.L[(typ[v]*7+a)*3+col];if(y<D[m|1<<v])D[m|1<<v]=y;}}return D[full];}
  void rec(int i,int j,double den){if(i==V){double mu=1;if(!keep){int run=1,tot=1;for(int v=2;v<V;v++){if(typ[v]==typ[v-1]&&deg[v]==deg[v-1]){if(left[v]>left[v-1])return;tot++;mu*=tot;if(left[v]==left[v-1]){run++;mu/=run;}else run=1;}else run=tot=1;}}
      int g=0;double w=mu/den;for(int v=0;v<V;v++){g+=left[v];w*=fac(u[v])/fac(left[v]);}for(int l=1;l<V;l++){M[0][l]++;M[l][0]++;}bool e=true;for(int a=0;a<V&&e;a++)for(int b=0;b<a;b++)if(M[a][b]&1){e=false;break;}
      out[e][g]+=w*best();if(keep&&e){C c;for(int v=0;v<V;v++)c.g[v]=left[v];c.w=1/den;for(int a=0;a<V;a++)for(int b=0;b<V;b++)c.m.push_back(M[a][b]);ev.push_back(c);}for(int l=1;l<V;l++){M[0][l]--;M[l][0]--;}return;}
    if(j>=V){rec(i+1,i+2,den);return;}int hi=min(left[i],left[j]);for(int x=0;x<=hi;x++){M[i][j]=M[j][i]=x;left[i]-=x;left[j]-=x;rec(i,j+1,den*fac(x));left[i]+=x;left[j]+=x;}M[i][j]=M[j][i]=0;}
  void run(int k_,const int*t,const int*d,const Tab&T_,int col_,int mode_,bool keep_){k=k_;V=k+1;typ=t;deg=d;T=T_;col=col_;mode=mode_;keep=keep_;memset(M,0,sizeof M);memset(out,0,sizeof out);for(int i=0;i<V;i++)u[i]=left[i]=i?deg[i]-1:deg[0]-k;rec(0,1,1.0);}};
extern "C" double split_all(int k,const int*typ,const int*deg,int nt,const double*L,const double*Fr){Half h;h.run(k,typ,deg,Tab{nt,0,0,L,Fr},1,0,false);double s=0;for(int g=1;g<40;g++){double x=h.out[0][g]+h.out[1][g];if(x>0)s+=fac(g)*x*x;}return s;}
extern "C" double mean_split(int k,const int*typ,const int*deg,int nt,const double*L,const double*Fr){Half h;h.run(k,typ,deg,Tab{nt,0,0,L,Fr},2,1,false);return h.out[0][0]+h.out[1][0];}
// all graphs except those with even multiplicities only: pairs of copies that are both internally even are enumerated
struct Cross{Gr g;Tab T;int V;Mat M;int r[8],c[8];double w,sum=0;void rec(int i,int j,double den){if(i==V){for(int b=0;b<V;b++)if(c[b])return;bool e=true;for(int a=0;a<V&&e;a++)for(int b=0;b<V;b++)if(M[a][V+b]&1){e=false;break;}if(e||!twoconnected(2*V,M))return;sum+=w/den*best_plain(g,T,M);return;}
  if(j==V){if(!r[i])rec(i+1,0,den);return;}int hi=min(r[i],c[j]);for(int x=0;x<=hi;x++){M[i][V+j]=M[V+j][i]=x;r[i]-=x;c[j]-=x;rec(i,j+1,den*fac(x));r[i]+=x;c[j]+=x;}M[i][V+j]=M[V+j][i]=0;}};
extern "C" double split_noteven(int k,const int*typ,const int*deg,int nt,const double*L,const double*Fr){Half h;Tab T{nt,0,0,L,Fr};h.run(k,typ,deg,T,1,0,true);double s=0;for(int g=1;g<40;g++){double o=h.out[0][g],e=h.out[1][g];if(o>0)s+=fac(g)*(o*o+2*o*e);}
  Cross X;X.g=make(k,2,typ,deg);X.T=T;X.V=k+1;double pu=1;for(int i=0;i<=k;i++)pu*=fac(h.u[i])*fac(h.u[i]);for(auto&a:h.ev)for(auto&b:h.ev){int ga=0,gb=0;for(int i=0;i<X.V;i++){X.r[i]=a.g[i];X.c[i]=b.g[i];ga+=a.g[i];gb+=b.g[i];}if(ga!=gb||!ga)continue;memset(X.M,0,sizeof X.M);for(int i=0;i<X.V;i++)for(int j=0;j<X.V;j++){X.M[i][j]=a.m[i*X.V+j];X.M[X.V+i][X.V+j]=b.m[i*X.V+j];}X.w=pu*a.w*b.w;X.rec(0,0,1.0);}return s+X.sum;}
