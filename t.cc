/*
    LA: linear algebra C++ interface library
    Copyright (C) 2008 Jiri Pittner <jiri.pittner@jh-inst.cas.cz> or <jiri@pittnerovi.com>

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

// g++ -D _GLIBCPP_NO_TEMPLATE_EXPORT -g testblas.cc testblas2.cc nrutil_modif.cc -L/usr/local/lib/atlas -lstrassen -lf77blas -lcblas -latlas -ltraceback -lbfd -liberty

#include <time.h>
#include "la.h"
#include "testoptimize.h"
#include "vecmat3.h"
#include "quaternion.h"
#include "permutation.h"
#include "polynomial.h"
#include "contfrac.h"
#include "simple.h"
#include "graph.h"
#include "numbers.h"
#include "miscfunc.h"
#include <unordered_map>


using namespace std;
using namespace LA_Vecmat3;
using namespace LA_Quaternion;
using namespace LA_Simple;
using namespace LA;



extern void test(const NRVec<double> &x);


double ad; 
void f1(const double *c)
{
ad=*c;
}

void f2(double *c)
{
*c=ad;
}


inline int randind(const int n)
{
	return int(RANDDOUBLE()*n);
}

complex<double> mycident (const complex<double>&x) {return x;}

void randomguess(NRVec<double> &v)
{
v.randomize(1);
}

void printme(const NRPerm<int> &p)
{
PERM_RANK_TYPE rank=p.rank();
int n=p.size();
cout<<p.rank()<<" "<<p;
NRPerm<int> qq(n,rank);
if(qq!=p)  laerror("error in rank algorithm");
for(int i=0; i<4; ++i)
	{
	NRVec_from1<int>  inv=p.inversions(i);
	NRPerm<int> q(i,inv);
	if(q!=p) laerror("error in inversions algorithm");
	}
}

void printme0(const NRPerm<int> &p)
{
cout<<p;
}

void printme1(const NRPerm<int> &p)
{
cout <<p.parity()<<' ';
cout<<p;
//cout<<p.inverse();
}


static NRMat<PERM_RANK_TYPE> Snmtable;
static int unitary_n;
static PERM_RANK_TYPE space_dim;
static NRVec<PermutationAlgebra<int,int> > allyoung;
static NRVec<NRMat<int> >allyoungmat;
static NRVec<NRMat<int> >allyoungregular;
static NRVec<int> allyoung_irrep;
int current_irrep;
int allyoung_index;

void yprintme(const YoungTableaux<int>&y)
{
cout <<y;
if(!y.is_standard()) laerror("internal error in young");
allyoung[allyoung_index] = y.young_operator();
cout <<"Young "<<allyoung_index<<" (irrep "<<current_irrep<<") = "<<allyoung[allyoung_index]<<endl;
allyoungmat[allyoung_index] = NRMat<int>(allyoung[allyoung_index],false);
allyoungregular[allyoung_index] = RegularRepresentation(allyoung[allyoung_index],Snmtable);
//cout <<"Matrix representation = "<<allyoungmat[allyoung_index];
cout <<"Regular representation = "<<allyoungregular[allyoung_index];
allyoung_irrep[allyoung_index]=current_irrep;
allyoung_index++;
}

void pprintme(const Partition<int> &p)
{
CompressedPartition<int> pc(p);
++current_irrep;
cout<<'['<<pc<<"]\n";


PERM_RANK_TYPE snd=p.Sn_irrep_dim();
cout<<"Sn IR dim "<<snd<<endl;

YoungTableaux<int> y(p);
PERM_RANK_TYPE dim=y.generate_all_standard(yprintme);

Partition<int> q=p.adjoint();
if(dim!=snd) laerror("inconsistency in standard tableaux generation");
PERM_RANK_TYPE und=p.Un_irrep_dim(unitary_n);
cout<<"U("<<unitary_n<<") IR dim "<<und<<endl;
space_dim += und*snd;
CompressedPartition<int> qc(q);
cout <<"("<<qc<<')';
cout<<" Class size "<<qc.Sn_class_size()<<endl;

cout <<"Chi= "<<Sn_character(p,q)<<endl;

/*
int nn=p.size();
YoungTableaux<int> y(p);
for(int i=1; i<=y.nrows(); ++i)
        {
        for(int j=1; j<=y[i].size(); ++j) y[i][j]= nn--;
	}
cout <<y;
YoungTableaux<int> yy(y);
yy.clear();
cout<<yy;
cout <<y;
*/
}

//test of NRMat::orthonormalize for one type: n vectors of length m as rows and as columns, unit and random positive metric;
//prints the orthonormality error, the largest element below the diagonal of Q^+ S A (zero when the span of the first j
//vectors is kept for every j), the same with 3 dependent vectors inserted and thr (rank and order of the kept ones),
//and the orthonormality for nearly dependent vectors against one pass of modified Gram-Schmidt
template<typename T>
static void orthotest(const char *name, const int n, const int m)
{
typedef typename LA_traits<T>::normtype R;
const R thr = 1000*std::numeric_limits<R>::epsilon();
cout <<name<<endl;
for(int metric=0; metric<2; ++metric) for(int rowcol=0; rowcol<2; ++rowcol)
	{
	NRMat<T> a(n,m); a.randomize(1.); //vectors as rows here, transposed below for rowcol==0
	NRMat<T> b(m,m); b.randomize(1.);
	NRSMat<T> s(m); {NRMat<T> bb=b.transpose(true)*b; for(int i=0;i<m;++i) for(int j=0;j<=i;++j) s(i,j)=bb(i,j);} //positive definite, hermitian
	NRMat<T> sfull(s);
	if(!metric) {sfull.clear(); for(int i=0;i<m;++i) sfull(i,i)=1;}
	//inner products of the rows of x and y: conj(x) S y^T
	#define GRAM(x,y) ((x).conjugate()*sfull*(y).transpose())
	NRMat<T> q = rowcol ? a : a.transpose();
	int r=q.orthonormalize(rowcol,metric?&s:NULL);
	if(!rowcol) q=q.transpose();
	NRMat<T> g=GRAM(q,q); for(int i=0;i<n;++i) g(i,i)-=(T)1;
	NRMat<T> u=GRAM(q,a); R low=0; for(int i=0;i<n;++i) for(int j=0;j<i;++j) low=max(low,(R)abs(u(i,j))); //u(i,j) = <q_i|a_j> vanishes for i>j
	cout <<(metric?"metric ":"unit   ")<<(rowcol?"rows":"cols")<<": kept "<<r<<" of "<<n<<" orthonormality "<<g.norm()<<" span "<<low;
	//dependent vectors: vector 2 = combination of 0 and 1, vector 5 = zero, last = copy of vector 3
	NRMat<T> d=a; d.copyonwrite();
	for(int l=0;l<m;++l) {d(2,l)=(T)2*d(0,l)-(T)3*d(1,l); d(5,l)=0; d(n-1,l)=d(3,l);}
	NRMat<T> qd = rowcol ? d : d.transpose();
	r=qd.orthonormalize(rowcol,metric?&s:NULL,thr);
	if(!rowcol) qd=qd.transpose();
	NRMat<T> gd=GRAM(qd,qd); for(int i=0;i<r;++i) gd(i,i)-=(T)1; //the rows from r on must be zero
	//the kept ones must be the orthonormalized vectors 0,1,3,4,6,...,n-2 in this order
	NRMat<T> e(n-3,m); for(int i=0,k=0;i<n-1;++i) if(i!=2&&i!=5) {for(int l=0;l<m;++l) e(k,l)=a(i,l); ++k;}
	NRMat<T> qe = rowcol ? e : e.transpose();
	qe.orthonormalize(rowcol,metric?&s:NULL);
	if(!rowcol) qe=qe.transpose();
	R dif=0; for(int i=0;i<n-3;++i) for(int l=0;l<m;++l) dif=max(dif,(R)abs(qd(i,l)-qe(i,l)));
	cout <<" | dependent: kept "<<r<<" (expected "<<n-3<<") orthonormality "<<gd.norm()<<" difference from the independent ones "<<dif<<endl;
	#undef GRAM
	}
//nearly dependent vectors (unit metric, rows): random vectors plus a large common component
NRMat<T> a(n,m); a.randomize(1.);
NRVec<T> c(m); c.randomize(1.);
for(int i=0;i<n;++i) for(int l=0;l<m;++l) a(i,l)=c[l]+(T)(R)1e-3*a(i,l);
NRMat<T> q=a; q.orthonormalize(true);
NRMat<T> g=q.conjugate()*q.transpose(); for(int i=0;i<n;++i) g(i,i)-=(T)1;
NRMat<T> o=a; o.copyonwrite(); //one pass of modified Gram-Schmidt
for(int j=0;j<n;++j)
	{
	for(int i=0;i<j;++i) {T f=0; for(int l=0;l<m;++l) f+=LA_traits<T>::conjugate(o(i,l))*o(j,l); for(int l=0;l<m;++l) o(j,l)-=f*o(i,l);}
	R nr=0; for(int l=0;l<m;++l) nr+=LA_traits<T>::sqrabs(o(j,l)); for(int l=0;l<m;++l) o(j,l)*=(T)(1/sqrt(nr));
	}
NRMat<T> go=o.conjugate()*o.transpose(); for(int i=0;i<n;++i) go(i,i)-=(T)1;
cout <<"nearly dependent vectors: orthonormality "<<g.norm()<<", one pass of modified Gram-Schmidt "<<go.norm()<<endl;
//completion of a basis: the columns of [A | 1] with thr give A orthonormalized followed by its orthogonal complement
NRMat<T> w(m,n+m); w.clear();
for(int i=0;i<n;++i) for(int l=0;l<m;++l) w(l,i)=a(i,l);
for(int l=0;l<m;++l) w(l,n+l)=1;
const int r=w.orthonormalize(false,NULL,thr);
NRMat<T> ww=w.submatrix(0,m-1,0,m-1);
NRMat<T> gw=ww.transpose(true)*ww; for(int i=0;i<m;++i) gw(i,i)-=(T)1;
R dq=0; for(int i=0;i<n;++i) for(int l=0;l<m;++l) dq=max(dq,(R)abs(ww(l,i)-q(i,l)));
cout <<"completion [A | 1]: kept "<<r<<" (expected "<<m<<") unitarity "<<gw.norm()<<" first vectors against A orthonormalized "<<dq<<endl;
}


//test of singular_decomposition with the vector of singular values longer than min(m,n): reconstruction error
//of A = U diag(s) V^+ from the full square U and V with s padded, the surplus elements (exactly zero), and the same
//singular values as with s of length min(m,n)
template<typename T>
static void svdpadtest(const char *name, const int m, const int n)
{
typedef typename LA_traits<T>::normtype R;
const int mn=min(m,n), mx=max(m,n);
NRMat<T> a(m,n); a.randomize(1.);
NRVec<R> s0(mn);
{NRMat<T> w=a; w.copyonwrite(); NRMat<T> u(m,m),v(n,n); singular_decomposition(w,&u,s0,&v,false);}
cout <<name<<" "<<m<<"x"<<n<<":";
for(int len=mn; len<=mx; ++len)
	{
	NRMat<T> w=a; w.copyonwrite();
	NRMat<T> u(m,m),v(n,n);
	NRVec<R> s(len); s=(R)7; //must be overwritten
	singular_decomposition(w,&u,s,&v,false); //v receives V^+
	R surplus=0, dif=0;
	for(int i=mn; i<len; ++i) surplus=max(surplus,(R)abs(s[i]));
	for(int i=0; i<mn; ++i) dif=max(dif,(R)abs(s[i]-s0[i]));
	NRMat<T> r(m,n); //U Sigma V^+ with the rectangular Sigma, elements beyond len are zero anyway
	for(int i=0; i<m; ++i) for(int j=0; j<n; ++j) {T x=0; for(int k=0; k<min(len,mn); ++k) x+=u(i,k)*(T)s[k]*v(k,j); r(i,j)=x-a(i,j);}
	cout <<" len "<<len<<" surplus "<<surplus<<" values "<<dif<<" reconstruction "<<r.norm();
	}
int refused=0;
for(int len=mn-1; len<=mx+1; len+=mx-mn+2) //too short and too long
	{
	NRMat<T> w=a; w.copyonwrite();
	NRMat<T> u(m,m),v(n,n);
	NRVec<R> s(len>0?len:1);
	if(len<=0) {++refused; continue;}
	try {singular_decomposition(w,&u,s,&v,false);} catch(...) {++refused;}
	}
cout <<" | wrong lengths refused: "<<refused<<" of 2"<<endl;
}

int main(int argc, char **argv)
{
sigtraceback(SIGSEGV,1);
sigtraceback(SIGABRT,1);
sigtraceback(SIGBUS,1);
sigtraceback(SIGFPE,1);

//cout.setf(ios::scientific);
cc:cout.setf(ios::fixed);
cout.precision(10);
cin.exceptions ( ifstream::eofbit | ifstream::failbit | ifstream::badbit );

cout <<"LA version = "<<LA::version<<endl;

NRVec<double> x(1.,10);
NRVec<double> y(2.,10);
NRVec<double> z(-2.,10);


if(0) test(x);

y.axpy(3,x);

y+=z;
/*
cout <<y;
NRVec<double> a(x);

NRVec<double> b;
b|=x;

NRVec<double> c;
c=a;

y =10. *y  ;

int i;
for(i=0;i<y.size();i++) cout <<y[i] <<" ";
cout <<"\n";

cout << y*z <<"\n";

z|=x;
z[1]=5;

cout <<"zunit= "<<z.unitvector()<<"\n";
cout <<"z= "<<z<<"\n";
test(x);

x = x*5;


cout <<"x= "<<x<<"\n";
cout <<"y= "<<y<<"\n";

NRVec<double> u;
u=x+y;
cout <<"u= "<<u<<"\n";

NRMat<double> aa(0.,3,3);
aa[0][0]=aa[1][1]=aa(2,2)=2.;

NRMat<double> bb(aa);

double *p;
aa.copyonwrite(); p= &aa[2][2];
*p=3.;
bb.copyonwrite(); bb(0,2)=1.;

cout << "aa= " <<aa <<"\n";
cout << "bb= " <<bb <<"\n";
cout <<"aa trace "<<aa.trace() <<"\n";
cout << "bbt= " <<bb.transpose() <<"\n";
NRMat<double> cc=aa & bb;
cout << "aa o+ bb= " << cc <<"\n";
cout << cc.rsum() <<"\n";
cout << cc.csum() <<"\n";

NRVec<double>w(3);
w[0]=1; w[1]=2;w[2]=3;
NRVec<double> v(0.,3);
v.gemv(0.,bb,'n',1.,w);
cout << " v= " <<v <<"\n";
v.gemv(0.,bb,'t',1.,w);
cout << " v= " <<v <<"\n";

*/
/*
const int n=6000;
NRMat<double> bb(1.,n,n);
for(int i=0;i<n;i++) for(int j=0;j<n;j++) bb[i][j]=2.;
for(int i=0;i<n;i++) for(int j=0;j<i;j++) {double t; t=bb[i][j] +bb[j][j]; bb[i][j]=t;bb[j][i]=t;}
*/

/*
NRMat<double> amat,bmat,cmat;
cin >>amat;
cin >>bmat;
cmat=amat*bmat;
cout<<cmat;
cmat.copyonwrite(); cmat[0][0]=0;
NRMat<double> amat(1.,2,2);
NRMat<double> bmat(amat);
NRMat<double> dmat(amat);
//NRMat<double>  cmat; cmat=bmat*2.;
NRMat<double>  cmat(bmat*2); //more efficient
dmat.copyonwrite(); dmat[0][0]=0;

cout<<amat;
cout<<bmat;
cout<<cmat;
cout<<dmat;


NRMat<double> amat;
NRVec<double>  avec;

cin >>amat;
cin >>avec;

cout << amat*avec;
cout << avec*amat;

NRVec<double> avec(0.,10);

f1(avec);
f2(avec);

NRVec<double> uu(3);
uu[0]=1; uu[1]=2; uu[2]=3;
cout << uu << (uu|uu) <<"\n";

NRSMat<double> sa(0.,3);
sa(0,0)=1; sa(0,2)=5; sa(2,2)=10;sa(1,0)=2;sa(1,1)=3; sa(2,1)=-1;

NRSMat<double> sb(0.,3);
sb(0,0)=-2; sb(0,2)=1; sb(2,2)=2;sb(1,0)=-1;sb(1,1)=7; sb(2,1)=3;

cout << "symetr\n" <<sa << -sa <<"\n";
cout << "symetr\n" <<sb <<"\n";

cout << "sa*sb\n" << sa*sb <<"\n";
cout << "sb*sa\n" << sb*sa <<"\n";

NRMat<double> m10(10.,3,3);
 cout << "10 + sa" << m10 + sa <<"\n";
*/

/*

const int dim=256;
NRMat<double> big1(dim,dim),big2(dim,dim),big3;
for(int i=0;i<dim;i++)
	for(int j=0;j<dim;j++)
		{
		big1[i][j]=i*i+j*j*j-3*j;
		big2[i][j]=i*i/(j+1)+j*j-3*j;
		}
double t=clock()/((double) (CLOCKS_PER_SEC));
big3= big1*big2;
cout <<" big1*big2 "<<big3[0][0]<<" time "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";

*/

if(0)
{
NRMat<double> atest, btest,ctest;
int cc;
cin >>cc;
cin>>atest;
cin>>btest;

NRMat<double> dtest(atest.nrows(),btest.ncols());
dtest.gemm(0., atest, 't', btest, 'n', 1.);
cout << dtest;

NRMat<double> etest(atest.nrows(),btest.ncols());
etest.strassen(0., atest, 't', btest, 'n', 1., cc);
cout << etest;
}

if(0)
{
int dim;
cin >>dim;
NRMat<double> big1(dim,dim),big2(dim,dim),big3,big4(dim,dim);
for(int i=0;i<dim;i++)
        for(int j=0;j<dim;j++)
                {
                big1[i][j]=i*i+j*j*j-3*j;
                big2[i][j]=i*i/(j+1)+j*j-3*j;
                }
double t=clock()/((double) (CLOCKS_PER_SEC));
big3= big1*big2;
cout <<" classical big1*big2 "<<big3[0][0]<<" time "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";

for (int c=64; c<=512;c+=64)
	{
	t=clock()/((double) (CLOCKS_PER_SEC));
	big4.strassen(0., big1, 'n', big2, 'n', 1., c);
	cout <<"cutoff "<<c<<" big1*big2 "<<big4[0][0]<<" time "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
	}
}

if(0)
{
NRMat<double> a(3,3),b;
NRVec<double> v(3);
for(int i=0;i<3;i++) for(int j=0;j<3;j++) { a[i][j]= i*i+j; v[i]=10-i;}
b=a;
b*= sin(1.)+1;
cout << a <<v;
a.diagmultl(v);
cout << a;
b.diagmultr(v);
cout << b;
}

if(0)
{
NRMat<double> a(3,3),b;
NRVec<double> v(10);
v[0]=2;v[1]=3;v[2]=1;v[3]=-3;v[4]=2;v[5]=-1;v[6]=3;v[7]=-2;v[8]=1;v[9]=1;
for(int i=0;i<3;i++) for(int j=0;j<3;j++) { a[i][j]= (i+j)/10.; }
cout <<a;
cout << a.norm() <<"\n";
b=a*a;
cout << b.norm() <<"\n";
cout << exp(a);
cout << exp(a.norm()) <<"\n";
cout << ipow(a,3);
cout<<ipow(a,11);
cout <<commutator(a,b);

}

if(0)
{
NRMat<double> a(3,3);
for(int i=0;i<3;i++) for(int j=0;j<3;j++) { a[i][j]= (i+j)/10.; }
NRSMat<double> b(a);
NRMat<double> c(b);
cout <<a;
cout <<b;
cout <<c;
}

if(0)
{
NRMat<double> a(3,3);
a[0][0]=1; a[0][1]=2;a[0][2]=3;
a[1][0]=4; a[1][1]=-5;a[1][2]=7;
a[2][0]=-3;a[2][1]=10;a[2][2]=2;
NRMat<double> b(2,3);
b[0][0]=1;b[0][1]=2;b[0][2]=3;
b[1][0]=2;b[1][1]=4;b[1][2]=6;
cout <<a;
cout <<b;
linear_solve(a,&b);
cout <<a;
cout <<b;
}

if(0)
{
NRMat<double> a(3,3);
for(int i=0;i<3;i++) for(int j=0;j<3;j++) { a[i][j]= (i+j)/10.; }
NRVec<double> b(3);
cout <<a;
diagonalize(a,b);
cout <<a;
cout <<b;
}

if(0)
{
NRSMat<double> a(3);
NRMat<double>v(3,3);
for(int i=0;i<3;i++) for(int j=0;j<3;j++) { a(i,j)= (i+j)/10.; }
NRVec<double> b(3);
cout <<a;
NRMat<double>c=(NRMat<double>)a; //nebo NRMat<double>c(a);
NRMat<double>d=exp(c);
diagonalize(a,b,&v);
cout <<b;
cout <<v;
cout <<d;
diagonalize(d,b);
cout <<b;
cout <<d;
}

if(0)
{
NRMat<double> a;
cin >>a ;
NRMat<double> abak=a;
NRMat<double> abak2=a;
NRMat<double> u(a.nrows(),a.nrows()),v(a.ncols(),a.ncols());
NRVec<double>s(a.ncols()<a.nrows()?a.ncols():a.nrows());
singular_decomposition(a,&u,s,&v,0);
cout <<u;
cout <<s;
cout <<v;
NRMat<double> sdiag(0., u.ncols(),v.nrows()); sdiag.diagonalset(s);
cout << "Error "<<(u*sdiag*v-abak).norm()<<endl;

NRMat<double> ai=calcinverse(abak2);
cout <<"regular inverse "<<ai;
NRVec<double>ss(s);ss.copyonwrite();
for(int i=0; i<ss.size(); ++i) if(ss[i]>1e-12) ss[i]=1./ss[i]; else ss[i]=0;
sdiag.diagonalset(ss);
NRMat<double> aii = v.transpose() *sdiag*u.transpose();
cout <<"svd inverse "<<aii;
cout << "Error in inverse "<< (aii-ai).norm()<<endl;
}

if(0)
{
NRMat<complex<double> > a;
cin >>a ;
NRMat<complex<double> > abak=a;
NRMat<complex<double> > u(a.nrows(),a.nrows()),v(a.ncols(),a.ncols());
NRVec<double>s(a.ncols()<a.nrows()?a.ncols():a.nrows());
singular_decomposition(a,&u,s,&v,0);
cout <<u;
NRMat<complex<double> > sdiag(0., u.ncols(),v.nrows());
NRVec<complex<double> > ss = s;
sdiag.diagonalset(ss);
cout <<sdiag;
cout <<v;
cout << "Error "<<(u*sdiag*v-abak).norm()<<endl;
}

if(0)
{
//diagonalize a general matrix and reconstruct it back; assume real eigenvalues
//double aa[]={1,2,3,4,-5,7,-3,10,2};
//NRMat<double> a(aa,3,3);
NRMat<double> a;
cin >>a;
cout <<a ;
int n=a.nrows();
NRMat<double> u(n,n),v(n,n);
NRVec<double>wr(n),wi(n);
gdiagonalize(a,wr,wi,&u,&v,0);
cout <<u;
cout <<wr;
cout <<wi;
cout <<v;

NRVec<double>z=diagofproduct(u,v,1);
for(int i=0;i<a.nrows();++i) wr[i]/=z[i];//account for normalization of eigenvectors
u.diagmultl(wr);
v.transposeme();
cout <<v*u;

}

if(0)
{
//diagonalize a general matrix and reconstruct it back; allow complex eigenvalues
NRMat<double> a;
cin >>a;
cout <<a ; 
int n=a.nrows();
NRMat<complex<double> > u(n,n),v(n,n);
NRVec<complex<double> >w(n);
gdiagonalize(a,w,&u,&v);
cout <<u;
cout <<w;
cout <<v;

NRVec<complex<double> >z=diagofproduct(u,v,1,1);
//NRMat<complex<double> > zz=u*v.transpose(1);
cout <<z;
//cout <<zz;
for(int i=0;i<a.nrows();++i) w[i]/=z[i];//account for normalization of eigenvectors
u.diagmultl(w);
cout <<v.transpose(1)*u;

}


if(0)
{
NRMat<double> a;
cin >>a;
int n=a.nrows();
NRMat<complex<double> > u(n,n),v(n,n);
NRVec<complex<double> >w(n);
gdiagonalize(a,w,&u,&v,0,n,0,1);
cout <<u;
cout <<w;
cout <<v;

NRVec<complex<double> >z=diagofproduct(u,v,1,1);
cout <<z;
for(int i=0;i<a.nrows();++i) w[i]/=z[i];//account for normalization of eigenvectors
cout <<u*v.transpose(1); //check biorthonormality
u.diagmultl(w);
cout <<v.transpose(1)*u;

}


if(0)
{
NRMat<complex<double> > a;
cin >>a;
int n=a.nrows();
NRMat<complex<double> > u(n,n),v(n,n);
NRVec<complex<double> >w(n);
gdiagonalize(a,w,&u,&v);
//gdiagonalize(a,w,&u,&v,0,n,0,1);
cout <<u;
cout <<w;
cout <<v;

NRVec<complex<double> >z=diagofproduct(u,v,1,1);
cout <<z;
for(int i=0;i<a.nrows();++i) w[i]/=z[i];//account for normalization of eigenvectors
cout <<u*v.transpose(1); //check biorthonormality
u.diagmultl(w);
cout <<v.transpose(1)*u;

}



if(0)
{
SparseMat<double> a(4,4);
NRVec<double> v(4);
v[0]=1;v[1]=2;v[2]=3;v[3]=4;
a=1.;
a.copyonwrite();
a.add(3,0,.5);
a.add(0,2,.2);
a.add(2,1,.1);
a.add(3,3,1.);
a.add(1,1,-1.);
SparseMat<double> c(a);
c*=10.;
cout <<a;
a.simplify();
cout <<a;
cout <<c;
NRMat<double>b(c);
cout <<b;
cout << b*v;
cout <<c*v;
cout <<v*b;
cout <<v*c;
}

if(0)
{
SparseMat<double> a(4,4),b(4,4);
a=1.;
a.copyonwrite();
a.add(3,0,.5);
b.add(0,2,.2);
b.add(2,1,.1);
b.add(3,3,1.);
b.add(1,1,-1.);
SparseMat<double>c=a+b;
cout <<c;
a.join(b);
cout<<a;
cout<<b;
}

if(0)
{
SparseMat<double> a(4,4),b(4,4);
a=0.; b=2;
a.add(3,0,.5);
a.add(0,2,.2);
a.add(1,1,1);
a.add(1,0,.2);
b.add(2,1,.1);
b.add(3,3,1.);
b.add(1,1,-1.);
NRMat<double> aa(a),bb(b);
SparseMat<double>c;
NRMat<double>cc;
//cout << NRMat<double>(c);
//cout <<cc;
//cout <<"norms "<<c.norm()<<" " <<cc.norm()<<endl;
cout <<"original matrix \n"<<aa;
cout <<(cc=exp(aa));
c=exp(a);
cout <<NRMat<double>(c);
cout <<"norms2 "<<c.norm()<<" " <<cc.norm()<<endl;
}

#define sparsity (n/4)
if(0)
{
for(int n=8; n<=1024*1024;n+=n)
	{
	SparseMat<double> aa(n,n);
	cout << "\n\n\ntiming for size "<<n<<endl;
	if(n<=512) {
	NRMat<double> a(0.,n,n);
	for(int i=0; i<sparsity;i++) a(randind(n),randind(n))=RANDDOUBLE();
	double t0=clock()/((double) (CLOCKS_PER_SEC));	
	//cout <<a;
	NRMat<double> b(exp(a));
	//cout <<b;
	cout <<"dense norm "<<b.norm() <<"\n";
	cout << "test commutator " <<commutator(a,b).norm() <<endl;
	double t1=clock()/((double) (CLOCKS_PER_SEC));    
	cout << "dense time " <<n<<' '<< t1-t0 <<endl;
	aa=SparseMat<double>(a);
	}
	else
	{
	for(int i=0; i<sparsity;i++) aa.add(randind(n),randind(n),RANDDOUBLE());
	}
	//cout <<aa;
	double t2=clock()/((double) (CLOCKS_PER_SEC));        
	SparseMat<double> bb(exp(aa));
	//cout <<bb;
	cout <<"sparse norm "<<bb.norm() <<"\n";
	cout << "test commutator " <<commutator(aa,bb).norm() <<endl;
        double t3=clock()/((double) (CLOCKS_PER_SEC));
	 cout <<"sparse length "<<bb.length()<<"\n";
        cout << "sparse time "<<n<<' ' << t3-t2 <<endl;
	}
}

if(0)
{
int n;
cin>>n;
	SparseMat<double> aa(n,n);
	for(int i=0; i<sparsity;i++) aa.add(randind(n),randind(n),RANDDOUBLE());
	SparseMat<double> bb=exp(aa);
	NRVec<double> v(n);
	 for(int i=0; i<n;++i) v[i]=RANDDOUBLE();
	NRVec<double> res1=bb*v;
	NRVec<double> res2=exptimes(aa,v);
	cout <<"difference = "<<(res1-res2).norm()<<endl;
}

if(0)
{
int n,k,m;
cin >>n>>k>>m;
{
NRMat<double> a(n,k),b(k,m),c(n,m),d(n,m);
for(int i=0;i<n;++i) for(int j=0;j<k;++j) a(i,j)= RANDDOUBLE();
for(int i=0;i<k;++i) for(int j=0;j<m;++j) b(i,j)= RANDDOUBLE();
c.gemm(0., a, 'n', b, 'n', .6);
SparseMat<double> aa(a);
d.gemm(0., aa, 'n', b, 'n', .6);
cout<<c<<d;
cout  <<"test error = "<<(c-d).norm()<<endl;
}
{
NRMat<double> a(k,n),b(k,m),c(n,m),d(n,m);
for(int i=0;i<k;++i) for(int j=0;j<n;++j) a(i,j)= RANDDOUBLE();
for(int i=0;i<k;++i) for(int j=0;j<m;++j) b(i,j)= RANDDOUBLE();
c.gemm(0., a, 't', b, 'n', .7);
SparseMat<double> aa(a);
d.gemm(0., aa, 't', b, 'n', .7);
cout<<c<<d;
cout  <<"test error = "<<(c-d).norm()<<endl;
}
{
NRMat<double> a(n,k),b(m,k),c(n,m),d(n,m);
for(int i=0;i<n;++i) for(int j=0;j<k;++j) a(i,j)= RANDDOUBLE();
for(int i=0;i<m;++i) for(int j=0;j<k;++j) b(i,j)= RANDDOUBLE();
c.gemm(0., a, 'n', b, 't', .8);
SparseMat<double> aa(a);
d.gemm(0., aa, 'n', b, 't', .8);
cout<<c<<d;
cout  <<"test error = "<<(c-d).norm()<<endl;
}
{
NRMat<double> a(k,n),b(m,k),c(n,m),d(n,m);
for(int i=0;i<k;++i) for(int j=0;j<n;++j) a(i,j)= RANDDOUBLE();
for(int i=0;i<m;++i) for(int j=0;j<k;++j) b(i,j)= RANDDOUBLE();
c.gemm(0., a, 't', b, 't', .9);
SparseMat<double> aa(a);
d.gemm(0., aa, 't', b, 't', .9);
cout<<c<<d;
cout  <<"test error = "<<(c-d).norm()<<endl;
}

}


if(0)
{
SparseMat<double> a(4,4),b(4,4),d;
a=0.; b=2;
a.add(3,0,.5);
a.add(0,2,.2);
a.add(1,1,1);
a.add(1,0,.2);
b.add(2,1,.1);
b.add(3,3,1.);
b.add(1,1,-1.);
NRMat<double> aa(a),bb(b),dd;
SparseMat<double>c;
NRMat<double>cc;

c=commutator(a,b);
cc=commutator(aa,bb);

cout <<cc;
cout <<NRMat<double>(c);
cout <<"norms2 "<<c.norm()<<" " <<cc.norm()<<endl;
}

/*
NRVec<double> v(10.,10);
v+= 5.;
cout <<v;
*/
if(0)
{
int n;
cin >>n;
NRMat<double> a(n,n);
for(int i=0;i<n;++i) for(int j=0;j<=i;++j)
	{
	a(i,j)= RANDDOUBLE();
	a(j,i)= RANDDOUBLE();
	}
NRMat<double> b; b|=a;
NRVec<double> er(n),ei(n);
NRMat<double> vr(n,n),vl(n,n);
gdiagonalize(b,er,ei,&vl,&vr,1,0,1,1);
cout <<er<<ei;
cout <<"left eivec\n"<<vl <<"right eivec\n"<<vr;
cout <<"test orthogonality\n" << vl.transpose() * vr;
NRMat<double> u=exp(a*.1);
gdiagonalize(u,er,ei,&vl,&vr,1,0,1,1);
cout <<er<<ei;
cout <<"left eivec\n"<<vl <<"right eivec\n"<<vr;
cout <<"test orthogonality\n" << vl.transpose() * vr;
}

if(0)
{
int k;
cin >>k;
int n=2*k;
NRMat<double> a(n,n);
//matrix with known spectrum
for(int i=0;i<n;++i) 
        {
	for(int j=0;j<k;++j) a(i,j)=j+1.+k*k-(i==j?0.:i+1.);
	for(int j=k; j<n; ++j) a(i,j)=i-j-k*k+(i==j?i+1.:0.);
        }
NRVec<double> er(n),ei(n);
NRMat<double> vr(n,n),vl(n,n);
cout <<"input matrix\n"<<a;
gdiagonalize(a,er,ei,&vl,&vr,1,0,1);
cout <<er<<ei;
cout <<"left eivec\n"<<vl <<"right eivec\n"<<vr;
cout <<"test orthogonality\n" << vl.transpose() * vr;
}


if(0)
{
int n;
cin>>n;
NRMat<double> a(n,n);
for(int i=0;i<n;++i) for(int j=0;j<i;++j)
        {
        a(i,j)= RANDDOUBLE();
        a(j,i)= -a(i,j);
        }
cout <<"a matrix \n"<<a;
cout<<"EXP\n";
NRMat<double> b=exp0(a);
cout <<"b=exp(a) matrix\n"<<b;

cout <<"LOG\n";
NRMat<double> c=log(b); //matrixfunction(a,&mycident,1);
cout <<"c=log(exp(a))\n"<<c <<"error: "<<(c-a).norm()<<endl;
cout <<"EXP-MY\n";
NRMat<double> e=exp(c);
cout <<"e=exp(c)\n"<<e;
cout<<"error2 = "<<(e-b).norm()<<endl;
}

if(0)
{
int n;
double f;
cin>>n >>f ;
NRMat<double> a(n,n);
NRVec<double>u(n),v,w;
for(int i=0;i<n;++i) 
        {
	u[i]=f*RANDDOUBLE();
	for(int j=0;j<n;++j)
       		 a(i,j)= f*RANDDOUBLE();
        }
//cout <<"a matrix \n"<<a;
//cout<<"EXP\n";
double t=clock()/((double) (CLOCKS_PER_SEC));
NRMat<double> b=exp0(a);
cout <<"exp0 took "<<clock()/((double) (CLOCKS_PER_SEC))-t<<endl;
//cout <<"b=exp0(a) matrix\n"<<b;
t=clock()/((double) (CLOCKS_PER_SEC));
NRMat<double> c=exp(a,true);
cout <<" horner exp  took "<<clock()/((double) (CLOCKS_PER_SEC))-t<<endl;
//cout <<"exp(a)\n"<<c;
cout<<"error1 = "<<(c-b).norm()/b.norm()<<endl;
t=clock()/((double) (CLOCKS_PER_SEC));
c=exp(a,false);
cout <<" tricky exp  took "<<clock()/((double) (CLOCKS_PER_SEC))-t<<endl;
cout<<"error2 = "<<(c-b).norm()/b.norm()<<endl;

v=b*u;
t=clock()/((double) (CLOCKS_PER_SEC));
w=exptimes(a,u);
cout <<"exptimes  took "<<clock()/((double) (CLOCKS_PER_SEC))-t<<endl;
cout <<"error of exptimes = "<<(v-w).norm()/v.norm()<<endl;


}


if(0)
{
int n;
cin>>n;
NRMat<double> a(n,n);
for(int i=0;i<n;++i) for(int j=0;j<=i;++j)
        {
        a(i,j)= .1*RANDDOUBLE();
        a(j,i)= a(i,j);
        }
NRMat<double> b=exp(a);
NRMat<double> s=exp(a*.5);
NRMat<double> y(0.,n,n);
NRMat<double> z(0.,n,n);
        double r;
int i=0;
y=b;z=1.;
cout << "norm = "<<b.norm(1.)<<endl;
do
        {
	NRMat<double> tmp=z*y*-1.+3.;
	NRMat<double> ynew=y*tmp*.5;
	z=tmp*z*.5;
	y=ynew;
        cout <<"iter "<<i <<" residue "<< (r=(y-s).norm())<<endl;
        ++i;
        } while(abs(r)>1e-10);
}


if(0)
{
int n=3;
NRMat<double> a(n,n);
 a(0,0)=1.;
        a(0,1)=2.;
        a(1,0)=2.;
        a(1,1)=6.;
a(2,2)=-4;
a(0,2)=1;
cout <<a;
double d;
NRMat<double> c=calcinverse(a,&d);
cout <<a<<c;
}

if(0)
{
NRMat<double> a(3,3);
NRMat<double> b=a;
for(int i=1; i<4;i++) b=b*b;
}

if(0)
{
NRMat<double> aa,bb,cc;
cin >>aa;
cc=copytest(aa);
cout <<cc;

NRMat<complex<double> > a,b,c;
a=complexify(aa);
c=copytest(a);
cout <<c;
b=log(a);
cout <<b;
cout <<exp(b);
}

if(0)
{
NRMat<complex<double> > a,b,c;
cin>>a;
c=copytest(a);
cout <<c;
b=log(a);
cout <<b;
cout <<exp(b);
}

if(0)
{
NRMat<double> a,b,c;
cin >>a;
c=copytest(a);
cout <<c;
}

if(0)
{
NRMat<double> a;
NRMat<double> b=exp(a);
NRMat<double> c=log(b);
cout <<a;
cout <<b;
cout <<c;
cout << (b-exp(c)).norm() <<endl;
}

if(00)
{
NRMat<double> a;
cin >>a;
NRMat<double> c=log(a); //matrixfunction(a,&mycident,1);
cout <<c;
NRMat<double> b=exp(c);
cout <<"exp(log(x))\n"<<b;
cout<<(b-a).norm()<<endl;
}

if(0)
{
//check my exponential with respect to spectral decomposition one
NRSMat<double> a;
cin >>a;
NRMat<double> aa(a);
NRMat<double> b=exp(aa);
NRMat<double> c=matrixfunction(a,&exp);
cout <<a;
cout <<b;
cout <<c;
cout << (b-c).norm()/b.norm() <<endl;
}

if(0)
{
//verify BCH expansion
NRMat<double> h;
NRMat<double> t;
cin >>h;
cin >>t;
NRMat<double> r1= exp(-t) * h * exp(t);
NRMat<double> r2=BCHexpansion(h,t,30);
cout <<r1;
cout <<r2;
cout <<"error = "<<(r1-r2).norm()<<endl;
}

if(0)
{
int dim; cin>>dim;
int degree; cin >>degree;
NRMat<double> h(dim,dim);
NRMat<double> t(dim,dim);
NRVec<double> x(dim);
h.randomize(1.);
t.randomize(1.);
x.randomize(2.);
NRVec<double> y1 = exp(-t) * h * exp(t) *x;
NRVec<double> y2 = BCHtimes(h,'n',t,'n',x,degree,true);
NRVec<double> y3  = exp(t) * h * exp(-t) *x;
NRVec<double> y4 = BCHtimes(h,'n',t,'n',x,degree,false);
cout <<"BCHtimes error = "<<(y1-y2).norm()<<endl;
cout <<"BCHtimes error = "<<(y3-y4).norm()<<endl;
}

if(0)
{
int n;
cin >>n;
SparseMat<double> a(n,n);
for(int i=0;i<n;++i) for(int j=0;j<=i;++j)
        {
        a.add(i,j,RANDDOUBLE());
        }
a.setsymmetric();
NRSMat<double> aa(a); 
NRMat<double> aaa(a); 
NRVec<double> w(n);
NRMat<double> v(n,n);
//cout <<aa;
diagonalize(aa, w, &v,0);
//cout <<w;
//cout <<v;
//cout << v*aaa*v.transpose(); 
cout <<  (v*aaa*v.transpose() - diagonalmatrix(w)).norm()<<endl;
}

if(0)
{
NRMat<complex<double> > a;
cin >>a;
NRMat<complex<double> > b=exp(a);
cout <<b;
}

if(0)
{
int n;
double d;
cin >>n;
NRMat<double> a(n,n);
//NRSMat<double> a(n);
for(int i=0;i<n;++i) for(int j=0;j<=i;++j)
        {
        a(j,i)=a(i,j)=RANDDOUBLE()*(i==j?10.:1.);
        }
cout <<a;
NRMat<double> y(1,n);
for(int i=0;i<n;++i) y(0,i)=RANDDOUBLE();
cout <<y;
linear_solve(a,&y,&d);
cout << y;
cout <<"det is "<<d<<endl;
}

if(0)
{
int n;
cin >>n;
SparseMat<double> a(n,n);
int spars=n*n/3;
        for(int i=0; i<spars;i++) a.add(randind(n),randind(n),RANDDOUBLE());

NRMat<double> aa(a);
NRVec<double> v(aa[0],n*n);

cout <<a;
cout <<aa;
cout <<v;

cout <<"test "<<aa.dot(aa)<<endl;
cout <<"test "<<v*v<<endl;
cout <<"test "<<a.dot(aa)<<endl;
cout <<"test "<<a.dot(a)<<endl;

}

if(0)
{
NRMat<double> amat,bmat;
cin >>amat;
cin >>bmat;
NRVec<double> v(amat.nrows());
diagonalize(amat,v,1,1,0,&bmat,1);
cout <<amat;
cout <<v;
}


if(0)
{
int n,m;
cin>>n >>m;
NRSMat<double> a(n);
NRVec<double> rr(n);

for(int i=0;i<n;++i) for(int j=0;j<=i;++j)
        {
        a(i,j)= RANDDOUBLE();
	if(i==j) a(i,i)+= .5*(i-n);
        }

NRSMat<double> aa;
NRMat<double> vv(n,n);
aa=a; diagonalize(aa,rr,&vv);
NRVec<double> r(m);
NRVec<double> *eivecs = new NRVec<double>[m];
davidson(a,r,eivecs,NULL,m,1,1e-6,1,200);

cout <<"Davidson energies " <<r;
cout <<"Exact energies " ;
for(int i=0; i<m; ++i) cout <<rr[i]<<" ";
cout <<endl;

cout <<"Eigenvectors compare:\n";
for(int i=0; i<m; ++i) 
	{
	cout <<eivecs[i];
	for(int j=0; j<n;++j) cout <<vv[j][i]<<" ";
	cout <<endl;
	}

}

if(0) //davidson of a non-symmetric matrix
{
int n,m;
cin>>n >>m;
NRMat<double> a(n,n);
NRVec<double> rr(n),ii(n);

double tmp=0.;
for(int i=0;i<n;++i) for(int j=0;j<n;++j)
        {
        a(i,j)= RANDDOUBLE();
        a(j,i)= RANDDOUBLE();
	if(i==j) a(i,i)+= .5*(i-n);
	tmp+= (a(i,j)-a(j,i))*(a(i,j)-a(j,i));
        }
cout <<"norm of asymmetry "<<sqrt(tmp)<<endl;	

NRMat<double> aa=a;
NRMat<double> vv=aa;
gdiagonalize(aa, rr, ii, NULL, &vv, 1, 0, 2, 0, NULL,NULL);
NRVec<double> r(m);
NRVec<double> *eivecs = new NRVec<double>[m];
davidson(a,r,eivecs,NULL,m,1,1e-6,1,200);

cout <<"Davidson energies " <<r;
cout <<"Exact energies " ;
for(int i=0; i<m; ++i) cout <<rr[i]<<" ";
cout <<endl;

cout <<"Eigenvectors compare:\n";
for(int i=0; i<m; ++i) 
	{
	cout <<eivecs[i];
	for(int j=0; j<n;++j) cout <<vv[j][i]<<" ";
	cout <<endl;
	}

}

//davidson of large very sparse matrix (10n/n^2)

#undef sparsity
#define sparsity (n*2)
if(0)
{
int n,m;
cin >>n>>m;
	SparseMat<double> aa(n,n);
	aa.setsymmetric();
	for(int i=0; i<sparsity;i++) aa.add(randind(n),randind(n),RANDDOUBLE());
	for(int i=0; i<n; ++i) aa.add(i,i,500*RANDDOUBLE());
NRVec<double> r(m);
davidson(aa,r,(NRVec<double> *)NULL,"eivecs",m,1,1e-5,0,300,300);
cout <<r;
}

//davidson of symmetric matrix and of its unsymmetric similarity transform
#undef sparsity
#define sparsity (n*2)
#define sparsity2 (n/5)
if(0)
{
int n,m;
cin >>n>>m;
        SparseMat<double> aa(n,n);
        aa.setsymmetric();
        for(int i=0; i<sparsity;i++) aa.add(randind(n),randind(n),RANDDOUBLE());
        for(int i=0; i<n; ++i) aa.add(i,i,500*RANDDOUBLE());
NRVec<double> r(m);
NRVec<double> r2(m);
davidson(aa,r,(NRVec<double> *)NULL,"eivecs",m,1,1e-5,1,300,300);
 SparseMat<double> bb(n,n);
for(int i=0; i<sparsity2;i++) bb.add(randind(n),randind(n),RANDDOUBLE());
SparseMat<double> e1,e2,cc;
e1=exp(bb);
e2=exp(bb*-1.);
aa.setunsymmetric();
cc=e1*aa*e2;
davidson(cc,r2,(NRVec<double> *)NULL,"eivecs2",m,1,1e-5,1,300,300);
cout <<"original matrix" <<r;
cout <<"transformed matrix" <<r2;
}

//davidson of large very sparse matrix unsymmetric matrix
#undef sparsity
#define sparsity (n)
if(0)
{
int n,m;
cin >>n>>m;
        SparseMat<double> aa(n,n);
        for(int i=0; i<sparsity;i++) 
		{
		int k= randind(n);
		int l= randind(n);
		double a=RANDDOUBLE();
		double b=RANDDOUBLE()-.5;
		aa.add(k,l,a);
		aa.add(l,k,a+b/20);
		}
        for(int i=0; i<n; ++i) aa.add(i,i,500*RANDDOUBLE());
NRVec<double> r(m);
davidson(aa,r,(NRVec<double> *)NULL,"eivecs",m,1,1e-5,0,300,300);
cout <<r;
}


if(0)
{
int n,m;
cin>>n >>m;
NRMat<double> a(n,m);
NRVec<double> b(n);
NRVec<double> x(m);

for(int i=0;i<n;++i) for(int j=0;j<m;++j)
        {
        //a(j,i)= 2*i*i*i-5*j+ +9*8*7*6*5*4*3*2/(i+j+1.)+3*(i*i+2*j*j*j);
	a(i,j)= RANDDOUBLE();
	if(i==j) a(i,i)+= .5*(i-n);
        }
for(int i=0;i<n;++i) b[i] = i;

NRVec<double> bb=b;
cout <<a;
//cout <<b;
NRMat<double>aa=a;
double d;
linear_solve(aa,bb,&d);
cout <<"det = "<<d<<endl;
//cout <<bb;
gmres(a,b,x,1,1e-10,100,1,0,1,0);
//conjgrad(a,b,x,1,1e-10,200,1,0,1);

cout <<"\nsolution compare:\n";
for(int i=0; i<m; ++i) 
	{
	cout <<"iterative solver: ";
	cout <<x[i];
	cout <<" direct solver:";
	cout <<bb[i];
	cout <<endl;
	}

}


if(0)
{
int n,m;
cin>>n >>m;
SparseMat<double> aa(n,m);
NRVec<double> b(n);
NRVec<double> x(m);

//tridiagonal
        for(int i=0; i<n; ++i) aa.add(i,i,RANDDOUBLE());
	for(int i=0; i<n-1; i+=1) aa.add(i,i+1,.002*RANDDOUBLE());
	for(int i=0; i<n-1; i+=1) aa.add(i+1,i,.002*RANDDOUBLE());

for(int i=0;i<n;++i) b[i] = i+1;
gmres(aa,b,x,1,1e-20,20,1,1,1,1000,1);
//conjgrad(aa,b,x,1,1e-10,1000,1,0,1);
}

if(0)
{
NRMat<double> A(3,3);
A=1.;
double *p = (double *)A;
*p=2.;
cout <<A;
}

#if 0 //@@@make a more realistic test
{
int i;
DIIS<NRVec<double> > diis(5);
int dim;
cin>>dim;
NRVec<double> solution(dim), deviation(dim);
for(i=0; i<dim; ++i) solution[i]=i&1 ? i/2.:-i-3.;
for(i=0; i<dim; ++i) deviation[i]= (i&2 ? 1:-1) * RANDDOUBLE();
double norm=1e100;
for(int iter=1; iter<100 && norm>1e-8 ; ++iter)
	{
	NRVec<double> trial=solution;
	trial.copyonwrite();
	for(i=0; i<dim; ++i) trial[i] += deviation[i]/iter;
	cout <<"iter "<<iter<<endl;
	cout << "trial "<<trial;
	cout <<"diis " << (norm=diis.extrapolate(trial)) <<endl;
	cout << "after diis "<<trial;
	deviation=trial-solution;
	}
}
#endif

if(0)
{
NRMat<double> a,b;
cin >>a;
b=realsqrt(a);
cout <<b;
cout <<b*b;
cout <<(b*b-a).norm();
}

if(0)
{
NRSMat<double> a;
NRMat<double> b;
cin >>a>>b;
cout <<a*b;
}

if(0)
{
NRMat<double> a,b;
cin >>a >>b;
cout <<a.oplus(b);
cout <<a.otimes(b);
}


//test of general square matrix eigenvector derivatives
if(0)
{
const bool biorthonormalize=1;

NRMat<double> a;
cin >>a;
if(a.nrows()!=a.ncols()) laerror("must be square matrix");
int n=a.nrows();

NRMat<double>vl(n,n),vr(n,n);
NRVec<double> wr(n),wi(n);
NRMat<double> awork(a);
gdiagonalize(awork,wr,wi,&vl,&vr,1,0,1,biorthonormalize);
for(int i=0; i<n; ++i) if(wi[i]) laerror("try another matrix with real eigenvalues");

NRMat<double> eival(0.,n,n);
eival.diagonalset(wr);

cout <<"test biorthonormality "<< (vl.transpose() * vr - 1.).norm()<<endl;

NRMat<double> hlp;
hlp = a *vr - vr * eival;
cout  <<"test right eivectors "<<hlp.norm()<<endl;

hlp= vl.transpose() * a - eival * vl.transpose();
cout  <<"test left eivectors "<<hlp.norm()<<endl;

hlp =  vl.transpose() * a * vr - eival;
cout  <<"test eigenvalues "<<hlp.norm()<<endl;

NRMat<double> ader(n,n);
for(int i=0; i<n; ++i)
	for(int j=0; j<n; ++j)
		ader(i,j) = RANDDOUBLESIGNED();

cout <<"eigenvalues\n"<<wr<<endl;



//compute numerical derivatives of eigenvectors
double  h=1e-5;
awork = a+ ader*h;
NRMat<double> vlx(n,n),vrx(n,n);
NRVec<double> wrx(n),wix(n);
gdiagonalize(awork,wrx,wix,&vlx,&vrx,1,0,1,biorthonormalize);
for(int i=0; i<n; ++i) if(wix[i]) laerror("try another matrix with real eigenvalues");

awork = a - ader*h;
NRMat<double> vly(n,n),vry(n,n);
NRVec<double> wry(n),wiy(n);
gdiagonalize(awork,wry,wiy,&vly,&vry,1,0,1,biorthonormalize);
for(int i=0; i<n; ++i) if(wiy[i]) laerror("try another matrix with real eigenvalues");

NRMat<double> vld,vrd;
NRVec<double> wrd;
vld = (vlx-vly) * (.5/h);
vrd = (vrx-vry) * (.5/h);
wrd = (wrx-wry) * (.5/h);

NRMat<double> vlg,vrg;
NRVec<double> wrg(n);

//compute analytic derivative
NRMat<double> tmp(n,n);
tmp.gemm(0.,vl,'t', ader * vr,'n',1.);
hlp |= tmp;
cout <<" C~+ VH C = \n"<<tmp<<endl;

tmp.diagonalof(wrg);
for(int i=0; i<n; ++i)
        for(int j=0; j<n; ++j)
		if(i!=j) tmp(i,j) /= (wr[j] - wr[i]); else  tmp(i,j) = 0.;
cout <<" old X matrix (tmp) \n"<<tmp<<endl;

NRMat<double> Y = tmp;
NRMat<double> S = vr.transpose() * vr;
cout <<"test S\n"<<S;
NRMat<double> tmp2 = S * tmp;
cout <<"test tmp2\n"<<tmp2;
Y.copyonwrite();
for(int i=0; i<n; ++i) Y(i,i) -= tmp2(i,i);

cout <<"Y matrix \n"<< Y;

NRMat<double> vri = calcinverse(vr);

NRMat<double> numX = vri * vrd;
cout <<" numerical X matrix \n"<< numX;
cout <<" numerical X matrix test = "<< (vr * numX - vrd).norm()<<endl;

vrg = vr * Y;

vlg = - (Y*vri).transpose();

//and compare
cout <<"eigenvalue numerical derivative\n"<<wrd<<endl;
cout <<"eigenvalue analytic derivative\n"<<wrg<<endl;
cout <<"eigenvalue derivative error = "<<(wrd-wrg).norm()<<endl;

//and for right eigenvectors
cout <<"right eigenvector  numerical derivative\n"<<vrd<<endl;
cout <<"right eigenvector  analytic derivative\n"<<vrg<<endl;
cout <<"right eigenvector derivative error = "<<(vrd-vrg).norm()<<endl;

//and for left eigenvectors
cout <<"left eigenvector  numerical derivative\n"<<vld<<endl;
cout <<"left eigenvector  analytic derivative\n"<<vlg<<endl;
cout <<"left eigenvector derivative error = "<<(vld-vlg).norm()<<endl;


}

//@@@@@@@make this derivative check in complex version


if(0)
{
try { laerror("test catch exception"); }
catch(LAerror x)
	{
	cout <<"caught exception: "<<x <<endl;
	}
laerror("test exception 2");
}

if(0)
{
NRVec<double> v(3);
v[0]=1; v[1]=2; v[2]=3;
NRVec<complex<double> > vv = v;
NRVec<double>u(v);
vv += u;
cout <<vv;
}

if(0)
{
complex<double> scale; cin >> scale;

NRMat<complex<double> > h; cin >>h; 
NRVec<complex<double> > x(h.nrows());
NRVec<complex<double> > y,z;

x.randomize(1.);

y=exptimes(h*scale,x,false,1.);
z=exptimes(h,x,false,scale);

cout <<x;
cout <<y;
cout <<z;
cout <<"Error "<<(y-z).norm()<<endl;

}

if(0)
{
int nocc,nvirt;
cin >>nocc>>nvirt;
int n=nocc+nvirt;
NRMat<double> t(nocc,nvirt);
t.randomize(0.5);
NRSMat<double> A(n);
A=1.;
for(int i=0; i<nocc;++i) for(int a=nocc; a<n; ++a) A(i,a) = t(i,a-nocc);
NRMat<double> B(n,n);
NRVec<double> E(n);
cout <<A;
NRSMat<double> Awork=A;
diagonalize(Awork,E,&B);
cout <<B<<E;
NRMat<double> U = A*B;
for(int p=0; p<n; ++p) E[p] = 1./E[p];
U.diagmultr(E);
cout << "Unitary\n"<<U;
cout <<"Error = "<<(U*U.transpose() -1.).norm()<<endl;
}

if(0)
{
double t;
NRMat<complex<double> > ham;
cin >>ham;
NRMat<double> hamreal = realpart(ham);
t=clock()/((double) (CLOCKS_PER_SEC));
NRMat<complex<double> >hamexp1 = exp(ham*complex<double>(0,1));
cout <<"dense exp time "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
SparseMat<complex<double> > h(ham);
h *= complex<double>(0,1);
h.simplify();
cout <<"norms of input (should be same) "<<ham.norm()<<" "<<h.norm()<<endl;
cout <<"length of hamiltonian "<<h.length()<<endl;
t=clock()/((double) (CLOCKS_PER_SEC));
SparseMat<complex<double> > hexp = exp(h);
cout <<"sparse exp time "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
cout <<"length of exp of ihamiltonian "<<hexp.length()<<endl;
NRMat<complex<double> >hamexp2(hexp);
cout <<"norm of results "<<hamexp1.norm() <<" "<<hamexp2.norm()<<endl;
cout <<"error = "<<(hamexp1-hamexp2).norm()<<endl;
NRMat<double> s,c;
t=clock()/((double) (CLOCKS_PER_SEC));
sincos(s,c,hamreal);
cout <<"dense sincos time "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
NRMat<complex<double> >hamexp3 = complexmatrix(c,s);
cout <<"sincos error = "<<(hamexp1-hamexp3).norm()<<endl;
SparseMat<double> hreal(hamreal);
SparseMat<double>  si,co;
t=clock()/((double) (CLOCKS_PER_SEC));
sincos(si,co,hreal);
cout <<"sparse sincos time "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
cout <<"length of sin,cos "<<si.length()<<" "<<co.length()<<endl;
NRMat<complex<double> >hamexp4 = complexmatrix(NRMat<double>(co),NRMat<double>(si));
cout <<"sincos error 2 = "<<(hamexp1-hamexp4).norm()<<endl;

NRVec<complex<double> > rhs(ham.ncols());
rhs.randomize(1.);
t=clock()/((double) (CLOCKS_PER_SEC));
NRVec<complex<double> > r1 = exptimes(ham*complex<double>(0,1),rhs);
cout <<"dense exptimes "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
t=clock()/((double) (CLOCKS_PER_SEC));
NRVec<complex<double> > r2 = exptimes(h,rhs);
cout <<"sparse exptimes "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
cout <<"exptimes error = "<<(r1-r2).norm()<<endl;
NRVec<complex<double> > siv,cov;
t=clock()/((double) (CLOCKS_PER_SEC));
//sincostimes(ham,siv,cov,rhs);
sincostimes(hamreal,siv,cov,rhs);
cout <<"dense sincostimes "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
cout <<"sincostimes errors = "<<(siv-s*rhs).norm()<<" "<<(cov-c*rhs).norm()<<endl;
NRVec<complex<double> > r3 = cov + siv*complex<double>(0,1);
cout <<"sincostimes error  = "<<(r1-r3).norm()<<endl;
/*
 * real sparse matrix times complex vector not implemented
NRVec<complex<double> > siv2,cov2;
t=clock()/((double) (CLOCKS_PER_SEC));
sincostimes(hreal,siv2,cov2,rhs);
cout <<"sparse sincostimes "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
NRVec<complex<double> > r4 = cov2 + siv2*complex<double>(0,1);
cout <<"sincostimes error 2 = "<<(r1-r4).norm()<<endl;
*/
}

if(0)
{
double t;
SparseMat<complex<double> > h;
cin >> h;
h *= complex<double>(0,1);
h.simplify();
cout <<"length of hamiltonian "<<h.length()<<endl;
t=clock()/((double) (CLOCKS_PER_SEC));
SparseMat<complex<double> > hexp = exp(h);
cout <<"sparse exp time "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
cout <<"length of exp hamiltonian "<<hexp.length()<<endl;
NRMat<complex<double> > he(hexp);
NRMat<complex<double> > hec(he);
NRMat<complex<double> > het(he);
hec.conjugateme();
het.transposeme();
//cout <<he;
cout <<"unitarity error "<<(hec*he).norm(1)<<endl;
cout <<"symmetry error "<<(het-he).norm()<<endl;
}

if(0)
{
int n;
cin >>n;
NRSMat<double> hd(n);
hd.randomize(1);
SparseSMat<double> h(hd);
NRMat<double> rd = hd*hd;
SparseSMat<double> r = h*h;
NRSMat<double>rx(r);
NRMat<double> r2(rx);
cout <<"Error = "<<(r2-rd).norm()<<endl;
}


if(0)
{
SparseSMat<double> h0;
cin>>h0;
cout <<"matrix read\n"; cout.flush();
SparseSMat<double> h1 = h0; //.submatrix(0,2047,0,2047);
SparseSMat<complex<double> > h = imagmatrix(h1);
double t=clock()/((double) (CLOCKS_PER_SEC));
SparseSMat<complex<double> > r = h*h;
cout <<"SparseSMat mult time "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
cout.flush();
t=clock()/((double) (CLOCKS_PER_SEC));
r = exp(h);
cout <<"SparseSMat exp time "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
cout.flush();
if(h.nrows()<=1024)
{
NRMat<complex<double> > h2(h); //not via NRSMat: complex NRSMat is hermitian, while i*h1 is complex symmetric
NRMat<complex<double> >r2 = exp(h2);
cout <<"error = "<<(r2-NRMat<complex<double> >(r)).norm()<<endl;
}
}


if(0)
{
int n;
cin >>n;
NRMat<double> a(n,n);
a.randomize(1);
for(int i=0; i<n; ++i) for(int j=0; j<i; ++j) {a(i,j)=0.;}
cout <<a;
NRMat<double> bb=a.transpose()*a;
NRMat<double> cc(bb);
NRMat<double> b(bb);
NRMat<double> c(cc);
cholesky(b,0);
cout <<b;
cout << "Error = "<<(b*b.transpose()-bb).norm()<<endl;
cholesky(c,1);
cout <<c;
cout << "Error = "<<(c.transpose()*c-cc).norm()<<endl;
}



if(0)
{
int n;
cin >>n;
NRMat<complex<double> > a(n,n);
a.randomize(1);
for(int i=0; i<n; ++i) for(int j=0; j<i; ++j) {a(i,j)=0.;}
for(int i=0; i<n; ++i) {a(i,i).imag(0.); if(a(i,i).real()<0) a(i,i).real(-a(i,i).real());}
cout <<a;
NRMat<complex<double> > bb=a.transpose(true)*a;
NRMat<complex<double> > cc(bb);
NRMat<complex<double> > b(bb);
NRMat<complex<double> > c(cc);
cholesky(b,0);
cout <<b;
cout << "Error = "<<(b*b.transpose(true)-bb).norm()<<endl;
cholesky(c,1);
cout <<c;
cout << "Error = "<<(c.transpose(true)*c-cc).norm()<<endl;

}

if(0)
{
int n;
cin >>n;
NRMat<double> bb(0.,n,n);
int nn=0;
for(int i=0; i<n; ++i) for(int j=i; j<n; ++j) {if(RANDDOUBLE()>0.995 || i==j) {++nn; bb(i,j)=bb(j,i)=RANDDOUBLE()*(i==j?10.:.5/(i+j)*(RANDDOUBLE()>.5?1:-1));}}
bb=bb*bb.transpose();
//cout <<bb;
nn=0;
for(int i=0; i<n; ++i) for(int j=i; j<n; ++j) if(abs(bb(i,j))>1e-16 || abs(bb(j,i))>1e-16 ) ++nn;
cout <<"Original filling = "<<nn*2./n/(n+1)<<endl;
NRMat<double> b(bb);
cholesky(b,0);
//cout <<b;
cout << "Error = "<<(b*b.transpose()-bb).norm()<<endl;
nn=0;
for(int i=0; i<n; ++i) for(int j=i; j<n; ++j) if(abs(b(i,j))>1e-16 || abs(b(j,i))>1e-16 ) ++nn;
cout <<"Cholesky factor filling = "<<nn*2./n/(n+1)<<endl;
}


if(0)
{
int n;
cin >>n;
NRMat<double> a(n,n);
a.randomize(1);
for(int i=0; i<n; ++i) for(int j=0; j<i; ++j) {a(i,j)=0.;}
cout <<a;
NRMat<double> bb=a.transpose()*a;
SparseSMat<double> cc(bb);
NRMat<double> b(bb);
cholesky(b,0);
cout <<b;
SparseSMat<double> c;
c= cc.cholesky();
cout <<c;
}


if(0)
{
int n;
cin >>n;
NRMat<complex<double> > a(n,n);
a.randomize(1);
for(int i=0; i<n; ++i) for(int j=0; j<i; ++j) {a(i,j)=0.;}
for(int i=0; i<n; ++i) {a(i,i).imag(0.); if(a(i,i).real()<0) a(i,i).real(-10.*a(i,i).real()); else a(i,i).real(10.*a(i,i).real());}
if(n<100)cout <<a;
NRMat<complex<double> > bb=a.transpose(true)*a;
SparseSMat<complex<double> > cc(bb);
if(n<100)cout <<"Input matrix\n"<<bb;
NRMat<complex<double> > b(bb);
//cholesky(b,0);
//if(n<100)cout <<"Dense Cholesky result\n"<<b;
SparseSMat<complex<double> > c;
c= cc.cholesky();
NRMat<complex<double> > cx(c);
if(n<100)cout <<"Sparse pivoted Cholesky result \n"<<cx;
if(n<100)cout <<"result of reconstruction\n"<<cx.transpose(true)*cx<<endl;
cout <<"Error = "<<(cx.transpose(true)*cx -bb).norm()<<endl;
}


if(0)
{
int n;
cin >>n;
SparseSMat<double> bh(n,n);
for(int i=0; i<=n/400; ++i) for(int j=i; j<n; ++j) {if(RANDDOUBLE()>0.995 || i==j) 
	{bh.add(i,j,RANDDOUBLE()*(i==j?10.:(RANDDOUBLE()>.5?1:-1)),false);}}
if(n<1000) cout <<"Random matrix\n"<<bh;
SparseSMat<double> bb(n,n);
bb.gemm(0.,bh,'c',bh,'n',1.);
if(n<1000) cout <<"Input matrix\n"<<bb;
cout <<"Original filling = "<<bb.simplify()<<endl;
SparseSMat<double> b = bb.cholesky();
if(n<1000) cout <<"Cholesky result\n"<<b;
SparseSMat<double> br(n,n);
br.gemm(0.,b,'c',b,'n',1.);
if(n<1000) cout <<"Result of reconstruction\n"<<br;
if(n<1000) cout <<"Difference\n"<<br-bb;
cout << "Error = "<<(br-bb).norm()<<endl;
cout <<"Cholesky factor filling = "<<b.simplify()<<endl;
}


if(0)
{
int n;
cin >>n;
NRMat<double> a(n,n),b(n,n);
a.randomize(1.);
b.randomize(1.);
NRMat<double>c;
double t=clock()/((double) (CLOCKS_PER_SEC));
int rep=1+10000000000LL/n/n/n;
cout <<"Repetitions " <<rep<<endl;
for(int i=0; i<rep; ++i) c=a*b;
cout <<"CPU time (ms) "<<(clock()/((double) (CLOCKS_PER_SEC))-t)*1000./rep <<"\n";
NRMat<double>cgpu;
a.moveto(gpu1);
b.moveto(gpu1);
 t=clock()/((double) (CLOCKS_PER_SEC));
for(int i=0; i<rep; ++i) cgpu=a*b;
cout <<"GPU time (ms) "<<(clock()/((double) (CLOCKS_PER_SEC))-t)*1000./rep <<"\n";
cgpu.moveto(cpu);
cout << "Error = "<<(c-cgpu).norm()<<endl;
}

if(0)
{
int n;
cin >>n;
NRMat<double> a(n,n);
a.randomize(1.);
NRVec<double> v(n);
v.randomize(1.);
NRSMat<double> as(n);
as.randomize(1.);
NRVec<double>w = a*v;
NRVec<double>ws = as*v;
NRMat<double>c(n,n);
c=exp(a);
a.moveto(gpu1);
v.moveto(gpu1);
as.moveto(gpu1);
NRVec<double>wgpu = a*v;
NRVec<double>wsgpu = as*v;
w.moveto(gpu1);
ws.moveto(gpu1);
cout << "Error gemv = "<<(w-wgpu).norm()<<endl;
cout << "Error symv = "<<(ws-wsgpu).norm()<<endl;
NRMat<double>cgpu;
cgpu=exp(a);
c.moveto(gpu1);
cout << "Error = "<<(c-cgpu).norm()<<endl;
}

if(0)
{
CSRMat<double> h0;
cin>>h0;
cout <<"matrix read\n"; cout.flush();
CSRMat<double> h1 = h0; 
CSRMat<complex<double> > h = imagmatrix(h1);
double t=clock()/((double) (CLOCKS_PER_SEC));
CSRMat<complex<double> > r = h*h;
cout <<"CSRMat mult time "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
cout.flush();
t=clock()/((double) (CLOCKS_PER_SEC));
r = exp(h);
cout <<"CSRMat exp time "<<clock()/((double) (CLOCKS_PER_SEC))-t <<"\n";
cout.flush();
if(h.nrows()<=1024)
{
NRMat<complex<double> > h2(h);
NRMat<complex<double> >r2 = exp(h2);
cout <<"error = "<<(r2-NRMat<complex<double> >(r)).norm()<<endl;
}
}


if(0)
{
NRMat<complex<double> > m;
ifstream f("libormat");
f >> m;
f.close();

NRVec<double> eivals(m.nrows());
NRMat<complex<double> > m_aux = m;
NRMat<complex<double> > m_test = m;

cout << "hermiticity error = " <<(m_aux.transpose(true) - m_aux).norm()<<endl; 
diagonalize(m,eivals);
cout << "eivals "<<eivals;
cout <<"eivecs "<<m<<endl;
NRVec<complex<double> > eivalsc(eivals);

NRMat<complex<double> > m4 =  m.transpose(true);

cout <<"unitarity error "<< (m4*m).norm(true)<<endl;

NRMat<complex<double> > m5(m.nrows(),m.nrows());
for(int i=0; i<m.nrows(); ++i)  for(int j=0; j<m.nrows(); ++j)
	m5(i,j) = complex<double>(m(j,i).real(), - m(j,i).imag());

cout << "conjugatetest "<<(m4-m5).norm()<<endl;

NRMat<complex<double> > m1= m_aux * m;
NRMat<complex<double> > m1x = m; m1x.diagmultr(eivalsc);
cout << "test m1 m1x "<<(m1-m1x).norm()<<endl;
NRMat<complex<double> > m2=  m.transpose(true) * m1;
//NRMat<complex<double> > m2b=  m * m_aux * m.transpose(true);
cout <<"check "<<m2<<endl;
//cout <<"checkb "<<m2b<<endl;
double err=0.;
for(int i=0; i<m.nrows(); ++i) for(int j=0; j<m.nrows(); ++j)
	if(i!=j) err += abs(m2(i,j));
cout <<"offdiagonality error = "<<err<<endl;

err=0; 
for(int i=0; i<m.nrows(); ++i) err += abs(m2(i,i) - eivals[i]);
cout <<"eigenvalue error = "<<err<<endl;


//test as general matrix
NRVec<complex<double> > ww(m.nrows());
NRMat<complex<double> > vl(m.nrows(),m.nrows()), vr(m.nrows(),m.nrows());
gdiagonalize(m_test,ww,&vl,&vr);
cout << "eivals "<<ww<<endl;
cout << "eivecs "<<vl<<vr<<endl;
NRMat<complex<double> > m3= vl.transpose(true)* m_aux *vr;
cout <<"check2 "<<m3;
 err=0.;
for(int i=0; i<m.nrows(); ++i) for(int j=0; j<m.nrows(); ++j)
        if(i!=j) err += abs(m3(i,j));
cout <<"offdiagonality error 2 = "<<err<<endl;

err=0;
for(int i=0; i<m.nrows(); ++i) err += abs(m3(i,i) - ww[i]);
cout <<"eigenvalue error = "<<err<<endl;



}

if(0)
{
NRMat<double> a;
cin >>a ;
double det=determinant_destroy(a);
cout << "det= "<<det<<endl;
}

if(0)
{
bitvector v(3);
v.assign(0,0);
v.assign(1,1);
v.assign(2,0);
cin >>v;
cout <<v;
}

if(0)
{
Quaternion<double> v,r,tmp,q,q1;
cin >>q;
q.normalize();
q1= q;
q1.conjugateme();
cout <<"test "<<q*q1<<endl;
cin >>v;
r= q*v*q1;
cout <<"rotated "<<r<<endl;
}

if(0)
{
Quaternion<double> q(1.);
Quaternion<double> p,r(q);
p=r;
q+=p;
q-=r;
r=p+q;
r+=Quaternion<double>(0,8,8,8);
r+= 2.;
r/=4.;
cout<<r<<endl;
Quaternion<double> s(-1,2,1,2);
Quaternion<double> t=r*s.conjugate();
cout <<t<<" "<<t[0]<<" "<<t.norm()<<endl;
Quaternion<double>tt = t.inverse();
cout <<tt<<" "<<t*tt<<endl;
r=s/t;
r.normalize();
cout<<r<<endl;
Mat3<double> rotmat;
quat2rotmat(r,rotmat);
cout << rotmat[0][1]<<endl;
r.normalize(NULL,true);
NRMat<double> rotmat2(3,3),rotmat3(3,3);
Quaternion<NRMat<double> > rotmatder;
rotmatder[0].resize(3,3);
rotmatder[1].resize(3,3);
rotmatder[2].resize(3,3);
rotmatder[3].resize(3,3);
normquat2rotmatder(r,rotmatder);
cout << rotmatder;
normquat2rotmat(r,rotmat2);
normquat2rotmat(-r,rotmat3);
cout << rotmat2<<endl;
cout << rotmat3<<endl;
Quaternion<double> rr;
rotmat2normquat(rotmat2,rr);
cout <<"orig "<<r<<endl;
cout <<"reconstruct "<<rr<<endl;
cout <<"diff " <<r-rr<<endl;
Vec3<double> eul;
r.normalize(NULL,true);
r.normquat2eulerzyx(eul);
cout<< "euler "<<eul[0]<<" " <<eul[1]<<" "<<eul[2]<<endl;
Quaternion<double> rback;
rback.eulerzyx2normquat(eul);
cout <<"q from euler back "<<endl<<r<<endl<<rback<<endl;
Mat3<double> rm;
euler2rotmat((double *)eul,rm,"xyz",false,false,false);
cout <<rm;
Vec3<double> eulback;
rotmat2euler((double *)eulback,rm,"xyz",false,false,false);
cout <<"euler back from rm error "<<eulback-eul<<endl;
Vec3<double> axis={0,1/sqrt(2),1/sqrt(2)};
Quaternion<double> rrr;
rrr.axis2normquat(axis,0.5);
NRVec<double> axis2(3);
double angle;
rrr.normquat2axis(&axis2[0],angle);
cout <<"back angle "<<angle<<" "<<axis2<<endl;
Vec3<double> vec={1,2,3};
Quaternion<double> qvec(vec);
Quaternion<double>  rvec = qvec.rotateby(rrr);
Quaternion<double>  rvec2 = qvec.rotateby(rrr.conjugate());
cout <<rvec<<endl;
cout <<rvec2<<endl;
Quaternion<double> rrvec = rvec.rotateby(rrr.conjugate());
cout <<rrvec<<endl;
Vec3<double>  rotvec;
rrr.rotate(rotvec,vec);
Quaternion<double> qq={1.5,2,-2,-1.123};
cout << " test "<<qq*qq<<endl;
cout <<"exp " <<exp(qq)<< " "<< log(exp(qq))-qq<<endl;
cout <<"log " <<log(qq)<<" "<< exp(log(qq))-qq<<endl;
cout <<"pow " <<pow(qq,0.5)<<" " <<pow(qq,0.5)*pow(qq,0.5)-qq<<endl;
Quaternion<double> qq2={-.5,1,2,3.23};
Mat3<double> m(1,2,3,4,5,6,7,8,-9);
NRMat<double> mm(m,3,3);
Vec3<double> v(10,20,30);
NRVec<double> vv(v,3);
cout << m*v<<mm*vv<<endl;
cout << v*m<<vv*mm<<endl;
Mat3<double> m2 = m.inverse();
cout<<m2<<m*m2<<m2*m<<endl;
NRMat<double> mm2(3,3); mm2=1.;
multiply_by_inverse(mm2,mm);
cout <<mm<<endl;
qq.normalize(NULL,true);
Vec3<double> xeul,yeul;
qq.normquat2euler((double *)xeul,"zyx");
qq.normquat2eulerzyx((double *)yeul);
cout <<xeul<< " "<<yeul<<endl;
Quaternion<double> xqq;
xqq.euler2normquat((double *)xeul,"zyx");
cout <<"normquat2euler test "<<endl<<qq<<endl<<xqq<<endl<<qq-xqq<<endl;
}


if(0)
{
NRVec<double> a,b,c;
cin >>a>>b;
c=a+b;
cout<<c;
}

if(0)
{
NRPerm<int> p;
cin >>p;
int n=p.size();
NRVec_from1<double> v(n);
int i;
for(i=1; i<=n; ++i) v[i]=10.*i;
cout <<v.permuted(p);
}

if(0)
{
int n;
CyclePerm<int> c;
cin>>c >>n;
c.simplify();
cout<<c<<endl;
NRPerm<int> p(c);
cout <<p;
CyclePerm<int> cc(p);
cout <<cc<<endl;
NRPerm<int> pp(cc);
cout <<(p == pp)<<endl;
cout <<(c == cc)<<endl;
CyclePerm<int> cc1,cc2;
cc1=cc.pow_simple(n);
cc2=cc.pow(n);
cout<<cc<<endl;
cout<<cc2<<endl;
cout <<(cc1 == cc2)<<endl;
}

if(0)
{
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);
int n;
cin >>n;
NRPerm<int> p(n);
p.randomize();
cout <<p;
CyclePerm<int> cc(p);
cout <<cc<<endl;
NRPerm<int> pp(cc,n);
cout <<pp;
if(pp!=p) laerror("inconsistency");
NRVec<double> v(n);
for(int i=0; i<n; ++i) v[i]=10.*(i+1);
NRVec<double> vv(v);
v.permuteme(cc);
cout <<v;
NRVec<double>  vvv= vv.permuted(pp);
cout<<vvv;
cout<<"error "<<(v-vvv).norm()<<endl;
}

if(0)
{
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);
int n;
cin >>n;
NRVec<double> v(n);
v.randomize(1.);
NRVec<double> vv(v);
NRPerm<int> p(n);
vv.sort(0,p);
NRVec<double> vvv=v.permuted(p,true);
NRVec<double> v4=vv.permuted(p,false);
cout<<v<<vv;
cout<<vvv<<v4<<p;
cout <<"error "<<(vv-vvv).norm() <<" "<<(v-v4).norm()<<endl;
}

if(0)
{
int n;
cin >>n;
NRPerm<int> p(n);
p.identity();
do{
cout <<p;
}while(p.next());
}

if(0)
{
int n;
cin >>n;
NRPerm<int> p(n);
int tot=p.generate_all_lex(printme);
cout <<"generated "<<tot<<endl;
}

if(0)
{
int n;
cin >>n;
NRPerm<int> p(n);
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);
for(int i=1; i<=n; ++i) p[i]=1+RANDINT32()%(n-1);
cout <<"Initial = "<<p<<endl;
int tot=p.generate_all_multi(printme0);
cout <<"generated "<<tot<<endl;
}

if(0)
{
int n; cin >>n;
NRPerm<int> p(n); 
NRVec_from1<int> classes; cin>>classes;
if(classes.size()!=p.size()) laerror("sizes do not match");
PermutationAlgebra<int,int> tot = p.list_restricted(classes,-2);
tot.copyonwrite();
cout <<"generated " <<tot.size()<<"\n"<<tot<<endl;
PermutationAlgebra<int,int> all= p.list_all();
all.sort();
cout <<"ALL\n"<<all;
}


if(0)
{
int n;;
cin >>n >>unitary_n;
Sn_characters<int> Sn(n);
cout <<Sn;
if(!Sn.is_valid()) laerror("internal error in Sn character calculation");

Snmtable = Multable(n);
cout <<"Multiplication table = "<<Snmtable<<endl;

cout <<"allyoung.resize "<<Sn.sumirrepdims()<<endl;
allyoung.resize(Sn.sumirrepdims());
allyoungmat.resize(Sn.sumirrepdims());
allyoungregular.resize(Sn.sumirrepdims());
allyoung_irrep.resize(Sn.sumirrepdims());
allyoung_index=0;


Partition<int> p(n);
space_dim=0;
int tot=p.generate_all(pprintme,0);
cout <<"partitions generated "<<tot<<endl;
if(tot!=partitions(n)) laerror("internal error in partition generation or enumerations");
if(space_dim!=longpow(unitary_n,n)) {cout<<space_dim<<" "<<ipow(unitary_n,n)<<endl;laerror("integer overflow or internal error in space dimensions");}

for(int i=0; i<allyoung.size(); ++i)
	{
	for(int j=0; j<allyoung.size(); ++j)
		{
		//	cout <<"Young "<<i<<" "<<allyoung[i]<<endl;
		//	cout <<"Young "<<j<<" "<<allyoung[j]<<endl;
		PermutationAlgebra<int,int> r=allyoung[i]*allyoung[j];
		NRMat<int> rm(r,false,n);
		NRMat<int> rm2 = allyoungmat[i]*allyoungmat[j];
		NRMat<int> rreg=RegularRepresentation(r,Snmtable);
		NRMat<int> rreg2=allyoungregular[i]*allyoungregular[j]; 
		cout <<"Product of Young "<<i<<" and "<<j<<" = "<<r<<endl;
		//cout<<"matrix "<<rm<<endl;
		if(i!=j && !r.is_zero()) cout <<"NONORTHOGONAL Young operators found "<<i<< " "<<j<<" (irreps "<<allyoung_irrep[i]<<" "<<allyoung_irrep[j]<<")\n";
		if(rreg!=rreg2) 
			{
			cout <<"Representation of product = "<<rreg;
			cout <<"Product of representations = "<<rreg2;
			laerror("internal error in multiplication of permutationalgebra");
			}
		if(rm!=rm2) laerror("internal error in matrix representation of permutationalgebra");
		if(allyoung_irrep[i]!=allyoung_irrep[j] && !r.is_zero()) laerror("internal error in PermutationAlgebra");
		}
	}
}



if(0)
{
int n;
cin >>n ;
Sn_characters<int> Sn(n);
cout <<Sn;
if(!Sn.is_valid()) laerror("internal error in Sn character calculation");
Polynomial<int> p(1);
p[0]=p[1]=1;
CycleIndex<int> c(Sn);
PERM_RANK_TYPE d;
Polynomial<int> pp=c.substitute(p,&d);
for(int i=0; i<p.degree(); ++i) if(d!=pp[i]) laerror("error in cycle index");
}

if(0)
{
int n,m;
double x;
cin >>n >>m >>x;
if(n<m) {int t=n; n=m; m=t;}
Polynomial<double> p(n),q(m);
p.randomize(1.);
q.randomize(1.);
NRVec<double> qq(q);
Polynomial<double> qqq(qq);
Polynomial<double> pp(n); pp.randomize(1.); 
p*=10.;
Polynomial<double> a,b;
p.polydiv(q,a,b);
Polynomial<double> r=p*q;
Polynomial<double> z=value(p,q); //p(q(x))
Polynomial<double> y=value(q,p); 
cout <<p;
cout <<q;
cout <<q.companion();
cout<<Sylvester(p,q);
cout <<a;
cout <<b;
cout <<r;
cout <<z;
cout << "polydiv test "<<(a*q+b -p).norm()<<endl;
cout << value(p,x)*value(q,x) -value(r,x)<<endl;
cout << value(p,value(q,x)) -value(z,x)<<endl;
cout << value(q,value(p,x)) -value(y,x)<<endl;
NRMat<double> u(5,5);
u.randomize(1.);
cout << (value(p,u)*value(q,u) -value(r,u)).norm()<<endl;

}

if(0)
{
int n;
cin >>n ;
NRVec<double> r(n);
//r.randomize(1.);
//wilkinson's ill-conditionel polynomial
for(int i=0; i<n;++i) r[i]=i+1;
double x0=r[0]*0.8+r[1]*0.2;
r.sort(0);
Polynomial<double> p=polyfromroots(r);
cout <<p;
cout <<r;
NRVec<double> rr= p.realroots(1e-10);
rr.resize(n,true);
cout <<rr;
cout <<"root error = "<<(r-rr).norm()<<endl;
double x=p.newton(x0);
double xdif=1e10;
for(int i=0; i<n; ++i) if(abs(x-r[i])<xdif) xdif=abs(x-r[i]);
cout<<"test newton "<<xdif<<endl;
}

if(0)
{
int n;
cin >>n ;
NRVec<double> x(n+1),y(n+1);
x.randomize(1.);
y.randomize(1.);
Polynomial<double> p=lagrange_interpolation(x,y);
cout <<x<<y<<p;
NRVec<double> yy=values(p,x);
cout<<"interpolation error= "<<(y-yy).norm()<<endl;
Polynomial<double>q=p.integral(2);
Polynomial<double>pp=q.derivative(2);
cout<<"test deriv. "<<(pp-p).norm()<<endl;
}

if(0)
{
int n;
cin >>n;
NRVec<double> rr(n);
rr.randomize(1.);
rr.sort(0);
if(rr.size()>2) rr[1]=rr[0];//make a degenerate root
NRVec<double> pr(2*n);
NRVec<double> qr(2*n);
pr.randomize(1.);
qr.randomize(1.);
for(int i=0; i<n; ++i) {pr[i]=qr[i]=rr[i];}
Polynomial<double> p=polyfromroots(pr);
Polynomial<double> q=polyfromroots(qr);
Polynomial<double> g=poly_gcd(p,q,1e-8);
cout <<"GCD ="<<g;
Polynomial<double> gg=svd_gcd(p,q,1e-13);
cout <<"SVDGCD ="<<gg;
NRVec<double> rrr=g.realroots(1e-5);
NRVec<double> rrrr=gg.realroots(1e-5);
cout <<rr<<rrr<<rrrr;
cout <<"test gcd "<<(rr-rrr).norm()<<endl;
cout <<"test svdgcd "<<(rr-rrrr).norm()<<endl;
}

if(0)
{
int n;
cin >>n;
Polynomial<double> p;
p.binomial(n);
Polynomial<double> q(1);
q[0]=q[1]=1.;
Polynomial<double> qq=q.pow(n);
cout <<"test binom "<<(p-qq).norm()<<endl;
}

if(0)
{
int n;
cin >>n ;
Polynomial<double> p=hermite_polynomial<double>(n);
cout <<"Hermite = "<<p<<std::endl;
cout <<"non-zero = "<< ((n&1)?p.odd_powers():p.even_powers())<<std::endl;
cout <<"value = "<<value(p,1.23456789)<<" "<<odd_value(p,1.23456789)+even_value(p,1.23456789)<<endl;
}

if(0)
{
NRVec<int> v({1,2,3,4});
cout <<v;
NRVec_from1<int> vv({1,2});
cout <<vv;
v.resize(0);
cout<<v;
NRMat<int> m({{1,2,3},{4,5,6}});
cout<<m;
NRMat_from1<int> mm({{1,2,3},{4,5,6}});
cout<<mm;
Vec3<double> x({1,2,3});
cout<<x<<endl;
Mat3<double> y({{1,2,3},{4,5,6},{7,8,9}});
cout <<y<<endl;
Quaternion<double> q({1,2,3,4});
cout<<q<<endl;
NRPerm<int> p({1,4,2,3});
cout <<p<<endl;
CyclePerm<int> c({NRVec_from1<int>({1,2}),NRVec_from1<int>({3,4,5})});
cout <<c;
Polynomial<double> pp({1,2,3,4,5});
cout<<pp;
}

if(0)
{
//prepare random symmetric mat3
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);

double scale;
cin >> scale;

NRMat<double> tmp(3,3);
tmp.randomize(scale);
Mat3<double> mm(tmp);
mm.symmetrize();
mm+= 1.;
NRMat<double> m(&mm[0][0],3,3);
cout <<m<<"3 3\n"<<mm<<endl;

NRVec<double> w(3);
diagonalize(m,w);
cout << w<<m;

Vec3<double> ww;
Mat3<double> vv;
mm.eivec_sym(ww,vv);
cout <<"3\n"<<ww<<"\n3 3\n"<<vv<<endl;

NRVec<double> www(&ww[0],3);
NRMat<double> vvv(&vv[0][0],3,3);
cout<<"eival error = "<<(w-www).norm()<<endl;
cout<<"eivec error = "<<(m.diffabs(vvv)).norm()<<endl; //just ignore signs due to arb. phases (not full check)
}

if(0)
{
//prepare random  mat3
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);

NRMat<double> tmp(3,3);
tmp.randomize(2.);
Mat3<double> mm(tmp);
NRMat<double> m(&mm[0][0],3,3);
cout <<m<<"3 3\n"<<mm<<endl;

double rr[2][3]={{1,2,3},{4,5,6}};
NRMat<double> r(rr);
cout<<r;

double d;
linear_solve(m,&r,&d);

Mat3<double> mmi=mm.inverse();
double dd=simple_gaussj(mm.elements(),rr);
cout <<"det="<<dd<<endl;
cout <<"error of inverse = "<<(mmi-mm).norm()<<endl;
cout <<"3 3\n"<<mm<<NRMat<double>(rr);

cout<<"linear solve det="<<d<<endl;
cout <<r;
cout <<"det error="<<d-dd<<endl;
cout <<"solution error="<<(r-rr).norm()<<endl;
}

if(0)
{
//prepare random  mat3
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);

simple_linfit<double,3> fit;
double funcs[3];
for(int i=0; i<100; ++i) 
	{
	double x = 10*RANDDOUBLESIGNED();
	funcs[0]=1;
	funcs[1]=x;
	funcs[2]=x*x;
	double y = 2*funcs[2] -3*funcs[1] + funcs[0];
	//cout <<"test "<<x<<" "<<y<<endl;
	fit.input(funcs,y);
	}
double det = fit.solve();
cout <<"det= "<<det<<" fit "<<fit<<endl;
}

if(0)
{
NRMat<double> m;
cin >>m;
int n=m.nrows();
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);
NRPerm<int> p(n);
p.randomize();
cout <<p;
NRMat<double> mm=m.permuted_rows(p);
cout <<mm;
}

if(0)
{
Rational<int> p,q;
cin>>p>>q;
cout <<p+q<<endl;
cout <<p-q<<endl;
cout <<p*q<<endl;
cout <<p/q<<endl;
}

if(0)
{
double x;
cin >>x;
ContFrac<long long> xx(x,20,1000000);
cout<<xx;
double y=xx.value();
cout <<y<<endl;
cout << "CF roundoff error = "<<x-y<<endl;
}

if(0)
{
int p,q;
cin>>p>>q;
ContFrac<int> xx(p,q);
double z=p; z/=q;
ContFrac<int> zz(z,20,100000);
ContFrac<int> yy=xx.reciprocal();
cout<<xx;
cout<<yy;
cout<<zz;
int pp,qq,rr,ss;
xx.convergent(&pp,&qq);
yy.convergent(&rr,&ss);
cout << pp<<" "<<qq<<endl;
cout << rr<<" "<<ss<<endl;
if(p!=pp ||q!=qq||qq!=rr||pp!=ss) cout<<"ContFrac error\n";
double zzz=zz.value();
cout <<z<<" "<<zzz<<endl;
}

if(0)
{
Rational<int> r({11,101});
ContFrac<int> x(r);
ContFrac<int> y= x+Rational<int>({2,3});
cout<<Rational<int>(y)<<endl;
ContFrac<int> z= x*Rational<int>({2,3});
cout<<Rational<int>(z)<<endl;
}

if(0)
{
ContFrac<int> x(11,101);
ContFrac<int> v(3,7);
ContFrac<int> y= x+v;
cout<<Rational<int>(y)<<endl;
ContFrac<int> z= x*v;
cout<<Rational<int>(z)<<endl;
BiHomographic<int> h({{{12,4},{3,1}},{{0,1},{-1,0}}});
ContFrac<int> zz=h.value(x,v);
cout<<Rational<int>(zz)<<endl;
cout<<(Rational<int>(x)+3)*(Rational<int>(v)+4)/(Rational<int>(x)-Rational<int>(v))<<endl;
}

if(0)
{
double x;
cin >>x;
ContFrac<int> xx(x,15,100000);
cout <<xx<<endl;
ContFrac<int> xm= -xx;
cout<< xm<<endl;
cout<<xx+xm<<endl;
}

if(0)
{
Rational<int> x;
cin >>x;
ContFrac<int> xx(x);
cout<<xx;
ContFrac<int> xm= -xx;
cout<< xm;
ContFrac<int> yy(-x);
cout<<yy;
ContFrac<int> ym= -yy;
cout<< ym;
cout <<"ZEROs\n"<<xx+xm<<" "<<yy+ym<<" "<<xx+yy<<" "<<xm+ym<<endl;
}

if(0)
{
double x;
cin >>x;
ContFrac<int> xx(x,25,100000);
ContFrac<int> xx1(x+1e-4,25,100000);
ContFrac<int> xx2(x-1e-4,25,100000);
xx.canonicalize();
xx1.canonicalize();
xx2.canonicalize();
cout<<"small "<<xx2<<endl;
cout<<"middle "<<xx<<endl;
cout<<"big "<<xx1<<endl;
cout << "TEST "<<(xx<xx1) <<" "<<(xx>xx2) <<endl;
}

if(0)
{
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);

double t=RANDINT32();
t/=(1L<<30);
t-=1;
cout <<"theta = "<<t<<endl;
NRMat<complex<double> > sz({{1,0},{0,-1}});
NRMat<complex<double> > szsz=sz.otimes(sz);
NRMat<complex<double> > c1not0({
			{1,0,0,0},
			{0,1,0,0},
			{0,0,0,1},
			{0,0,1,0},
			});
NRMat<complex<double> > itszsz= szsz * complex<double>(0,t);
NRMat<complex<double> > expitszsz = exp(itszsz);
cout <<expitszsz;
NRMat<complex<double> > id({{1,0},{0,1}});
NRMat<complex<double> > rz(2,2); rz.clear();
double c=cos(t);
double s=sin(t);
rz(0,0) = complex<double>(c,s);
rz(1,1) = complex<double>(c,-s);
NRMat<complex<double> >  idrz = id.otimes(rz);
NRMat<complex<double> > test = c1not0 * idrz *c1not0;
cout <<test;
cout <<"Error = "<<(expitszsz-test).norm()<<endl;
}

if(0)
{
NRVec<double> x({1,2,3});
NRVec<double> y({4,5,6});
//cout <<x.concat(y);
x.append(10.);
x.prepend(11.);
cout <<x;
x.concatme(y);
cout <<x;
}

if(0)
{
double x;
cin>>x;
cout <<mantissa(x,20)<<endl;
}

if(0)
{
double  t,t2;
int s;
cin>>t>>s;
bitvector m = mantissa(t,64,s);
cout <<m<<std::endl;
bitvector_decimal(t2,m,-s);
cout <<t2<<endl;
}

if(0)
{
int n;
cin >>n;
NRMat<std::complex<double> > a(n,n);
a.randomize(1);
NRMat<std::complex<double> > ah=a.transpose(true);
NRMat<std::complex<double> > b=a-ah;
//general non-symmetric unitary matrix
NRMat<std::complex<double> > u=exp(b);
NRMat<std::complex<double> > bsym(b),banti(b);
bsym.copyonwrite();
banti.copyonwrite();
for(int i=0; i<n; ++i) for(int j=0; j<n; ++j)
	{
	bsym(i,j).real(0);
	banti(i,j).imag(0);
	}
NRMat<std::complex<double> > usym=exp(bsym);
NRMat<std::complex<double> > uanti=exp(banti);
cout <<b<<u;
cout<<bsym<<usym;
//usym is unitary symmetric complex
cout<<banti<<uanti;
//uanti is unitary real
NRMat<std::complex<double> > uh=u.transpose(true);
NRMat<std::complex<double> > usymh=usym.transpose(true);
NRMat<std::complex<double> > uantih=uanti.transpose(true);
cout <<"error of unitarity of u*uh = "<<(u*uh).norm(1.)<<endl;
cout <<"error of unitarity of usym*usymh = "<<(usym*usymh).norm(1.)<<endl;
cout <<"error of unitarity of uanti*uantih = "<<(uanti*uantih).norm(1.)<<endl;
cout <<"expected nonzero norm of commutator of sym and anti parts = "<<commutator(bsym,banti).norm()<<endl;
cout <<"expected nonzero norm of difference between u and usym*uanti = "<<(u-usym*uanti).norm()<<endl;
NRSMat<double> hs(n);
hs.randomize(1);
NRMat<double> h(hs);
NRMat<std::complex<double> > ih=imagmatrix(h);
NRMat<std::complex<double> > c=commutator(bsym,ih);
//cout <<"commutator of two sym parts = "<<c<<endl; //is antisymmetric
NRMat<std::complex<double> > uc=exp(c);
NRMat<std::complex<double> > usym2=exp(ih);
cout <<"error of unitarity of uc = "<<(uc*uc.transpose(true)).norm(1.)<<endl;
cout <<"error of unitarity of usym2 = "<<(usym2*usym2.transpose(true)).norm(1.)<<endl;
NRMat<std::complex<double> > up = exp(bsym+ih);
cout <<"error of unitarity of up = "<<(up*up.transpose(true)).norm(1.)<<endl;
cout <<"expected nonzero norm of difference between up and usym*usym2 = "<<(up-usym*usym2).norm()<<endl;
NRMat<std::complex<double> > ubch1 = exp(bsym+ih+c*0.5);
cout <<"error of unitarity of ubch1 = "<<(ubch1*ubch1.transpose(true)).norm(1.)<<endl;
cout <<"expected nonzero norm of difference between ubch1 and usym*usym2 = "<<(ubch1-usym*usym2).norm()<<endl;
}

if(0)
{
int n;
cin >>n;
NRSMat<double> hs(n);
hs.randomize(1);
NRMat<double> h(hs);
//since H is real, the unitary U will be symmetric and its complex conjugation thus equal to hermitian conjugation
NRMat<std::complex<double> > ih=imagmatrix(h);
NRMat<std::complex<double> > u=expi(h);
NRMat<std::complex<double> > uh = u.transpose(true);
NRMat<std::complex<double> > uc = u.conjugate();
NRMat<std::complex<double> > ut = u.transpose(false);
cout <<"error of symmetry of exp(iH) = "<<(u-ut).norm()<<endl;
NRMat<std::complex<double> > uct = uc.transpose(false);
cout <<"error of uct - uh = "<<(uct-uh).norm()<<endl;
//cout <<u << uc<<uh;
cout <<"nonunitarity of u*uh = "<<(u*uh).norm(1.)<<endl;
cout <<"nonunitarity of u*uc = "<<(u*uc).norm(1.)<<endl;
NRMat<std::complex<double> > uu=exp(ih);
NRMat<std::complex<double> > uuh = uu.transpose(true);
cout <<"nonunitarity of uu = "<<(uu*uuh).norm(1.)<<endl;
cout <<"error of complex exponential = "<<(u-uu).norm()<<endl;
NRMat<double> d(h);
NRVec<double> e(n);
diagonalize(d,e);

//now try similarity transformed H
NRMat<double> a(n,n);
a.randomize(1);
NRMat<double> ainv = calcinverse(a);
NRMat<double> atr = a.transpose();
NRMat<double> ainvtr = ainv.transpose();
cout <<"error of inverse = "<<(a*ainv).norm(1.)<<endl;
NRMat<double> hbar = ainv * h * a;
NRVec<double> er(n),ei(n);
NRMat<double> hwork(hbar);
gdiagonalize(hwork,er,ei);
er.sort();
cout <<"errors of isospectral eigenvalues = "<<(er-e).norm()<<" "<<ei.norm()<<endl;
NRMat<std::complex<double> > uubar=expi(hbar);
NRMat<std::complex<double> > ubar = NRMat<std::complex<double> >(ainv) * u * NRMat<std::complex<double> >(a);
cout <<"error of similarity transformed exponential = "<<(ubar-uubar).norm()<<endl;
NRMat<std::complex<double> > ubarh = ubar.transpose(true);
NRMat<std::complex<double> > ubarh2 =  NRMat<std::complex<double> >(atr) * u.transpose(true) * NRMat<std::complex<double> >(ainvtr);
cout <<"error of ubar hermit conjugation = "<<(ubarh-ubarh2).norm()<<endl;
NRMat<std::complex<double> > uubarh = uubar.transpose(true);
//cout <<"H = "<<h;
//cout <<"Hbar = "<<hbar;
//cout <<"U = "<<u;
//cout <<"Ubar = "<<ubar;
NRMat<std::complex<double> > ubartest2=ubar*ubarh;
cout <<"expected nonunitarity of ubar = "<<ubartest2.norm(1.)<<endl;
NRMat<std::complex<double> > uubartest=uubarh*uubar;
cout <<"expected nonunitarity of uubar = "<<uubartest.norm(1.)<<endl;
NRMat<std::complex<double> > uubartest2 = NRMat<std::complex<double> >(atr) * u.transpose(true) * NRMat<std::complex<double> >(ainvtr * ainv) * u * NRMat<std::complex<double> >(a);
cout <<"expected nonunitarity of explicit uubar = "<<uubartest2.norm(1.)<<endl;
//pseudounitarity
NRMat<std::complex<double> > ubarc = ubar.conjugate();
NRMat<std::complex<double> > ubarc2 =  NRMat<std::complex<double> >(ainv) * u.conjugate() * NRMat<std::complex<double> >(a);
cout <<"error of ubar complex conjugation = "<<(ubarc-ubarc2).norm()<<endl;
NRMat<std::complex<double> > uubarc = uubar.conjugate();
NRMat<std::complex<double> > ubartest2c=ubar*ubarc;
cout <<"nonpseudounitarity of ubar = "<<ubartest2c.norm(1.)<<endl;
NRMat<std::complex<double> > uubartestc=uubarc*uubar;
cout <<"nonpseudounitarity of uubar = "<<uubartestc.norm(1.)<<endl;
NRMat<std::complex<double> > uubartest2c = NRMat<std::complex<double> >(ainv) * u.conjugate() * NRMat<std::complex<double> >(a * ainv) * u * NRMat<std::complex<double> >(a);
cout <<"nonpseudounitarity of explicit uubar = "<<uubartest2c.norm(1.)<<endl;
}

if(0)
{
laerror("test exception");
}

if(0)
{
NRSMat<char> adj;
cin >>adj;
NRVec<int> clique = findclique(adj);
cout <<"First clique is "<<clique<<endl;
cout <<"Check adjacency of the clique: "<<adj.submatrix(clique)<<endl;
NRVec<int> cover = cliquecover(adj);
cout <<"Clique cover is "<<cover<<endl;
NRPerm<int> p(cover.size());
cover.sort(0,p,true);
cout<<"permutation to disentabgle the cliques = "<<p<<endl;
NRSMat<char> adjperm = adj.permuted(p);
cout <<"resorted graph = "<<adjperm<<endl;
}

if(0)
{
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);

Mat3<double> a;
a.randomize(10.);
cout<<a<<endl; 
Vec3<double> b;
b.randomize(10.);
cout <<b<<endl;
Vec3<double> x = a.linear_solve(b);
cout <<x<<endl;
cout <<"linear solve error = "<<(b-a*x).norm()<<endl;
}

if(0)
{
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);

Mat3<double> a;
a.randomize(10.);
cout<<a<<endl;
Mat3<double> ata = a.transpose()*a;
Mat3<double> work(ata);
Vec3<double> w;
Mat3<double> v;
work.eivec_sym(w,v,true);
//cout <<w<<endl<<sqrt(w[0])<<" "<<sqrt(w[1])<<" "<<sqrt(w[2])<<" "<<endl<<endl<<v<<endl;

Mat3<double> aat = a*a.transpose();
Mat3<double> work2(aat);
Vec3<double> w2; 
Mat3<double> v2;
work2.eivec_sym(w2,v2,true);
//cout <<w2<<endl<<sqrt(w2[0])<<" "<<sqrt(w2[1])<<" "<<sqrt(w2[2])<<" "<<endl<<endl<<v2<<endl;
//cout <<"dets  "<<v2.determinant()<<" "<<v.determinant()<<endl;

Mat3<double> u3,v3;
Vec3<double> w3;
a.svd(u3,w3,v3);
cout <<"Mat3 SVD\n";
cout <<u3<<endl<<w3<<endl<<endl<<v3.transpose()<<endl<<endl;
cout <<"Mat3 SVD dets "<<u3.determinant()<<" "<<v3.determinant()<<endl;


NRMat<double> aa(a);
NRMat<double> uu(3,3),vv(3,3);
NRVec<double> ss(3);
singular_decomposition(aa,&uu,ss,&vv,0);
cout <<"REGULAR SVD\n";
cout <<uu<<ss<<vv<<endl;

cout <<"svd dets  "<<determinant(uu)<<" "<<determinant(vv)<<endl;

Mat3<double> ainv= a.inverse();
Mat3<double> ainv2= a.svdinverse();
cout <<endl<<"Inverse via svd\n"<<ainv2<<endl;
cout <<"Difference of inverses = "<<(ainv-ainv2).norm()<<endl;
}

if(0)
{
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);

int n;
cin >>n;
bitvector v(n);
v.randomize();
do{
	cout <<v << " NLZ "<<v.nlz()<<" DEG "<<v.degree()<<" NTZ "<<v.ntz()<<endl;
	v>>=1;
}while(!v.iszero());
	cout <<v << " NLZ "<<v.nlz()<< " DEG "<<v.degree()<<" NTZ "<<v.ntz()<<endl;

v.randomize();

for(int i=0; i<n; ++i) 
	{
	cout <<v << " size "<<v.size()<<" NLZ "<<v.nlz()<< " DEG "<<v.degree()<<" NTZ "<<v.ntz()<<endl;
        v<<=1;
	}
	cout <<v << " size "<<v.size()<<" NLZ "<<v.nlz()<< " DEG "<<v.degree()<<" NTZ "<<v.ntz()<<endl;

v.randomize();
for(int i=0; i<v.size(); ++i) cout <<(v<<i)<<endl;
}

if(0)
{
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);

int n;
cin >>n;
bitvector v(n),u(n);
u.randomize();
v.randomize();
bitvector w=u*v;
bitvector z=v*u;
cout <<u<<endl;
cout <<v<<endl;
cout <<w<<endl;
if(w!=z) laerror("error in bitvector multiplication");
if(w.degree()!=v.degree()+u.degree()) laerror("error in degree or multiplication");
cout <<w/u-v<<endl;
cout <<w%u<<endl;
cout <<w/v-u<<endl;
cout <<w%v<<endl;
if(!(w/u-v).is_zero()) laerror("error in division");
if(!(w/v-u).is_zero()) laerror("error in division");
if(!(w%u).is_zero()) laerror("error in division");
if(!(w%v).is_zero()) laerror("error in division");
cout <<w.gcd(u)-u<<endl;
cout <<w.gcd(v)-v<<endl;
if(!(w.gcd(u)-u).is_zero()) laerror("error in gcd");
if(!(w.gcd(v)-v).is_zero()) laerror("error in gcd");

u.randomize();
v.randomize();
bitvector g=u.gcd(v);
bitvector l=u.lcm(v);
cout <<u<<endl;
cout <<v<<endl;
cout <<g<<endl;
cout <<l<<endl;
cout <<l/u - v/g<<endl;
cout <<l/v - u/g<<endl;
cout <<l%u<<endl;
cout <<l%v<<endl;
cout <<u%g<<endl;
cout <<v%g<<endl;
if(!(l/u - v/g).is_zero()) laerror("error in gcd");
if(!(l/v - u/g).is_zero()) laerror("error in gcd");
if(!(l%u).is_zero()) laerror("error in gcd");
if(!(l%v).is_zero()) laerror("error in gcd");
if(!(u%g).is_zero()) laerror("error in gcd");
if(!(v%g).is_zero()) laerror("error in gcd");
}

if(0)
{
uint64_t n;
cin >>n;
cout <<factorization(n)<<" phi = "<<eulerphi(n)<<endl;
uint64_t a;
do {
	a=RANDINT64()%n;

	}while(gcd(a,n)!=1);
cout <<"E-F test "<<powmod(a,eulerphi(n),n)<<endl;
}

if(0)
{
bitvector ir; cin >>ir;
if(!ir.is_irreducible()) laerror("input must be an irreducible polynomial");
bitvector a; cin >>a;
bitvector ai = a.field_inv(ir);
cout<< "inverse = "<<ai<<endl;
cout<<"check1 " <<(a*ai)%ir<<endl;
cout<<"check2 " <<a.field_mult(ai,ir)<<endl;

bitvector c=a.composition(ai);
bitvector cc=a.field_composition(ai,ir);
cout <<c<<endl;
cout <<c%ir<<endl;
cout <<cc<<endl;
}

if(0)
{
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);

int d;
cin >>d;
bitvector ir=find_irreducible(d,3);
if(ir.is_zero()) ir=find_irreducible(d,5);
if(ir.is_zero()) ir=find_irreducible(d,7);
if(ir.is_zero()) {cout<<"cannot find IR polynomial\n"; exit(1);}


cout <<"IR = "<<ir<<endl;
if(!ir.is_irreducible()) laerror("error in IR finder");
else cout <<"IS irreducible\n";
bitvector a(d);
do { a.randomize(); }while(a.is_zero());
cout <<"A = "<<a<<endl;
bitvector aa=a;
cout <<"A+1 = "<<++aa<<endl;
cout <<"A+1-1 = "<<--aa<<endl;
if(a!=aa) laerror("error in inc/dec");
bitvector g=ir.gcd(a);
cout<<"GCD A,IR = "<<g<<endl;
if(!g.is_one() && !a.is_zero()) laerror("ERROR IN is_irreducible\n");
bitvector ai = a.field_inv(ir);
cout <<"I = "<<ai<<endl;
bitvector check = a.field_mult(ai,ir);
cout<<"check " <<check<<endl;
if(!check.is_one()) laerror("error in GF(2^n) inversion");
bitvector s=a.field_sqrt(ir);
cout <<"test a "<<a<<endl;
cout <<"tests2 "<<s.field_mult(s,ir)<<endl;
cout <<"test s "<<s<<endl;
bitvector dif=a - s.field_mult(s,ir);
if(!dif.is_zero()) laerror("error in gf 2^n sqrt");
}


if(0)
{
int n;
cin>>n;
NRPerm<int> p(n);
PermutationAlgebra<int,int> a=p.list_all();
for(int i=0; i<a.size(); ++i)
	if(a[i].weight!=a[i].perm.parity()) laerror("internal error in parity");
}

if(0)
{
/*this is kucharskiP antisymmetrizer just without parsing the input
generate antisymmetrization operator for Brandow diagrams in the Kucharski convention
               #NOTE: permgener conserves order in the subsets,
                #this means that the permuted elements label places
                #in the expression, not the indices, since places
                #correspond to already existing antisymmetry
                #in principle it would be more logical to printout permutation of places rather than indices
                #but this is more convenient for further processing
P "i/j,k l" input is 
2
3 1 2 2
1 3
*/

NRVec<NRVec_from1<int> > groups;
cin >> groups;
int ntot=0;
for(int i=0; i<groups.size(); ++i) ntot+=groups[i].size();
NRVec_from1<INDEXNAME> indices(ntot);
for(int i=1; i<=ntot; ++i) sprintf(indices[i].name,"%c",'i'+i-1);

PermutationAlgebra<int,int> a=general_antisymmetrizer(groups,-2,true);
cout <<"PA = "<<a<<endl;
for(int i=0; i<a.size(); ++i)
	{
	cout << (a[i].weight==1?'+':'-');
	NRVec_from1<INDEXNAME> pindices=applypermutation(a[i].perm,indices,true);
	for(int j=1; j<=pindices.size(); ++j) cout <<pindices[j];
	cout <<endl;
	}
}

if(0)
{
NRMat<double> a;
cin>>a;
cout <<a.rsum()<<endl;
cout <<a.csum()<<endl;
}

if(0)
{
int n;
cin>>n;
int count=0;
for(int i=4; i<=n; ++i)
for(int j=3; j<i; ++j)
for(int k=2; k<j; ++k)
for(int l=1; l<k; ++l)
	++count;

cout <<count<<" "<<binom(n,4)<<endl;
}

if(0)
{
int d,n;
cin>>d>>n;
unsigned long long s1;
s1=simplicial(d,n);
cout <<s1<<" "<<binom(n+d-1,d)<<endl;
unsigned long long s2 = simplicial(d,n+1);
for(unsigned long long  s=s1; s<s2; ++s) 
	{
	int i=inverse_simplicial(d,s);
	if(i!=n) cout <<"Error "<<s<<" " <<i<<endl;
	}
}

if(0)
{
NRVec<int> d({6,2,1,4,3,5});
d.copyonwrite();
netsort(d.size(),&d[0]);
cout <<d;
}


if(0)
{
INDEXGROUP g;
g.number=3;
g.symmetry= -1;
g.offset=1;
g.range=5;

Tensor<double> epsilon(g);
epsilon.clear();
cout <<epsilon.size()<<endl;

for(LA_largeindex s=0; s<epsilon.size(); ++s)
	{
	SUPERINDEX I = epsilon.inverse_index(s);
	int sign;
	LA_largeindex ss=epsilon.index(&sign,I);
	if(ss!=s || sign!=1) 
		{
		cout <<"offset = "<<s<<endl;
		cout <<"index = "<<I<<endl;
		laerror("Internal error in tensor index calculation");	
		}
	}

NRVec<LA_index> I({1,2,3});
NRVec<NRVec<LA_index> > II(I,1);
epsilon.lhs(II)=1;
II.copyonwrite();
II[0][0]=3;
II[0][1]=2;
II[0][2]=1;

epsilon *= 2.;
epsilon.lhs(1,2,3) -= 1.;

cout <<epsilon(1,2,3)<<" "<<epsilon(3,2,1)<<endl;

for(int i=0; i<epsilon.data.size(); ++i) epsilon.data[i]=10*i;
cout <<epsilon.data;
cout <<epsilon;
}

if(0)
{
int n=3;
NRVec<INDEXGROUP> s(4);
for(int i=0; i<4; ++i) 
	{
	s[i].number=1;
	s[i].symmetry=0;
	s[i].offset=0;
	s[i].range=n;
	}
Tensor<double> t(s);
t.randomize(1.);
INDEXNAME list[4]={"i","j","k","l"}; 
t.names=list;
cout <<t;
NRPerm<int> p({3,1,4,2});
Tensor<double> tt=t.permute_index_groups(p);
cout <<tt;
for(int i=0; i<n; ++i)
	for(int j=0; j<n; ++j)
		for(int k=0; k<n; ++k)
			for(int l=0; l<n; ++l)
				{
				if(t(i,j,k,l)!=tt(k,i,l,j)) laerror("error in permute_index_groups");
				}
}

if(0)
{
int n=3;
NRVec<INDEXGROUP> s(4);
for(int i=0; i<4; ++i) 
	{
	s[i].number=2;
	s[i].symmetry=0;
	s[i].offset=0;
	s[i].range=n;
	}
Tensor<double> t(s);
t.randomize(1.);
INDEXNAME list[8]={"i1","i2","j1","j2","k1","k2","l1","l2"}; 
t.names=list;
NRPerm<int> p({3,1,4,2});
Tensor<double> tt=t.permute_index_groups(p);
cout <<tt;
}


if(0)
{
int n=5;
INDEXGROUP g;
g.number=4;
g.symmetry= 0;
//g.symmetry= 1;
//g.symmetry= -1;
g.offset=0;
g.range=n;

Tensor<double> e(g);
e.randomize(1.);
INDEXNAME list[4]={"i","j","k","l"};
e.names=list;
Tensor<double> eu = e.unwind_index(0,1);
Tensor<double> eu2 = e.unwind_index(0,2);
Tensor<double> eu3 = e.unwind_index(0,3);

cout <<e<<endl;


for(int i=0; i<n; ++i)
        for(int j=0; j<n; ++j)
                for(int k=0; k<n; ++k)
                        for(int l=0; l<n; ++l)
                                {
				if(e(i,j,k,l)!=eu(j,i,k,l)) laerror("error in unwind_index");
				if(e(i,j,k,l)!=eu2(k,i,j,l)) laerror("error2 in unwind_index");
				if(e(i,j,k,l)!=eu3(l,i,j,k)) laerror("error3 in unwind_index");
				}
}

if(0)
{
int n=2;
NRVec<INDEXGROUP> g(4);
for(int i=0; i<4; ++i)
	{
	g[i].number=1;
	g[i].symmetry= 0;
	g[i].offset=0;
	g[i].range=n+i;
	}

Tensor<double> e(g);
e.randomize(1.);

cout<< "E shape = "<<e.shape<<endl;
Tensor<double> eu = e.unwind_index(1,0);
cout<< "Eu shape = "<<eu.shape<<endl;
Tensor<double> eu2 = e.unwind_index(2,0);
cout<< "Eu2 shape = "<<eu2.shape<<endl;
Tensor<double> eu3 = e.unwind_index(3,0);
cout<< "Eu3 shape = "<<eu3.shape<<endl;

for(int i=0; i<n; ++i)
        for(int j=0; j<n+1; ++j)
                for(int k=0; k<n+2; ++k)
                        for(int l=0; l<n+3; ++l)
                                {
                                if(e(i,j,k,l)!=eu(j,i,k,l)) laerror("error in unwind_index");
				if(e(i,j,k,l)!=eu2(k,i,j,l)) laerror("error2 in unwind_index");
                                if(e(i,j,k,l)!=eu3(l,i,j,k)) laerror("error3 in unwind_index");
                                }
}




if(0)
{
int n=5;
INDEXGROUP ag;
ag.number=4;
ag.symmetry= 1;
ag.offset=0;
ag.range=n;

Tensor<double> a(ag);
a.randomize(1.);
INDEXNAME alist[4]={"i","j","k","l"};
a.names=alist;


INDEXGROUP bg;
bg.number=3;
bg.symmetry= 0;
bg.offset=0;
bg.range=n;

Tensor<double> b(bg);
b.randomize(1.);
INDEXNAME blist[3]={"a","i","b"};
b.names=blist;


INDEXLIST il1(1);
il1[0]={0,0};
INDEXLIST il2(1);
il2[0]={0,1};
INDEXNAME clist[1]={"i"};
NRVec<INDEXNAME> cl(clist);
Tensor<double> cc = a.contractions(il1,b,il2);
Tensor<double> ff = a.contractions(b,cl);
Tensor<double> dd = a.contraction(0,0,b,0,1);
Tensor<double> ee = a.contraction(b,"i");
cout <<cc;
cout <<dd;
cout <<ee;
cout <<ff;

INDEXGROUP cga;
cga.number=3;
cga.symmetry= 1;
cga.offset=0;
cga.range=n;

INDEXGROUP cgb;
cgb.number=2;
cgb.symmetry= 0;
cgb.offset=0;
cgb.range=n;

NRVec<INDEXGROUP> shape({cgb,cga});

Tensor<double> c(shape);
c.clear();

for(int i=0; i<n; ++i)
	for(int j=0; j<=i; ++j)
		for(int k=0; k<=j; ++k)
			for(int l=0; l<n; ++l)
				for(int m=0; m<n; ++m)
					{
					for(int p=0; p<n; ++p)
						c.lhs(m,l,k,j,i) += a(p,i,j,k) * b(m,p,l);
					if(abs(c(m,l,k,j,i)-cc(m,l,k,j,i))>1e-13) laerror("internal error in contractions");
					if(abs(c(m,l,k,j,i)-dd(m,l,k,j,i))>1e-13) laerror("internal error in contraction");
					if(abs(c(m,l,k,j,i)-ee(m,l,k,j,i))>1e-13) laerror("internal error in named contraction");
					if(abs(c(m,l,k,j,i)-ff(m,l,k,j,i))>1e-13) laerror("internal error in named contractions");
					}

//cout <<c;
}


//test unwind_indices
if(0)
{
int n=5;
INDEXGROUP g;
g.number=4;
g.symmetry= -1;
g.offset=0;
g.range=n;

Tensor<double> e(g);
e.randomize(1.);
INDEXNAME list[4]={"i","j","k","l"};
e.names=list;


INDEXLIST il(2);
il[0]= {0,1};
il[1]= {0,3};
Tensor<double> eu = e.unwind_indices(il);

for(int i=0; i<n; ++i)
        for(int j=0; j<n; ++j)
                for(int k=0; k<n; ++k)
                        for(int l=0; l<n; ++l)
                                {
				if(e(i,j,k,l)!=eu(j,l,i,k)) laerror("error in unwind_indces");
				}
cout <<e;
cout <<eu;
}

if(0)
{
int n=5;
INDEXGROUP g;
g.number=2;
//g.symmetry= 1;
g.symmetry= 0;
g.offset=0;
g.range=n;

Tensor<double> e(g);
e.randomize(1.);
INDEXLIST il(2);
il[0]= {0,1};
il[1]= {0,0};
Tensor<double> eu = e.unwind_indices(il);

for(int i=0; i<n; ++i)
        for(int j=0; j<n; ++j)
                for(int k=0; k<n; ++k)
                        for(int l=0; l<n; ++l)
                                {
				if(e(i,j)!=eu(j,i)) laerror("error in unwind_indces");
				}
cout <<e;
cout <<eu;
}

if(0)
{
NRVec<double> a({1.,10.,100.});
NRVec<double> b({1.,2.,3.});
Tensor<double> aa(a);
Tensor<double> bb(b);
cout << aa*bb;
}

if(0)
{
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);

bitmatrix a(4,4);
a.randomize();
a.reset(0,0);
a.set(3,3);
bitmatrix b(a);
bitmatrix c=a;
cout <<a;
cout <<b;
cout <<c;
}

if(0)
{
NRMat<double> m;
cin >>m;
NRVec<double> v(m);
cout <<v;
NRMat<double> mm(v,m.nrows(),m.ncols());
cout <<mm;
cout <<m.getcount()<<" "<<v.getcount()<<" "<<mm.getcount()<<endl;
}

if(0)
{
NRVec<double> v(12);
v.randomize(1.);
cout <<v;
cout<<"sorted\n";
v.printsorted(cout,1,false);
cout<<"abssorted\n";
v.printsorted(cout,1,true);
}

if(0)
{
NRSMat<double> v(4);
v.randomize(1.);
cout <<v;
cout<<"smat sorted\n";
v.printsorted(cout,1,false);
}

if(0)
{
NRMat<double> v(4,5);
v.randomize(1.);
cout <<v;
cout<<"mat sorted\n";
v.printsorted(cout,1,false);
}


if(0)
{
//grassmann product of n identical rank=2 tensors in m-dim space
int n,m;
cin >>n>>m;

//generate the source tensor
INDEXGROUP g;
g.number=2;
g.symmetry= 0;
g.offset=0;
g.range=m;
Tensor<double> x(g);
x.randomize(1);

cout <<x;

int sign;
for(int j=0; j<m; ++j) 
for(int i=0; i<m; ++i) 
	{
	FLATINDEX I(2);
	I[0]=i; I[1]=j;
	cout <<" test "<<i<<" "<<j<<" "<<x.index(&sign,I)<<endl;
	}

NRMat<double> xm=x.matrix();
cout <<xm;

Tensor<double> xu=x.unwind_index(0,0);
NRMat<double> xum=xu.matrix();
cout <<xum;

Tensor<double> xut=x.unwind_index(0,1);
NRMat<double> xutm=xut.matrix();
cout <<xutm;

if((xum-xutm.transpose()).norm()>1e-14) laerror("error in unwinding");


//generate antisymmetrizer of even indices, with identity on odd indices
NRVec<NRVec_from1<int> > indexclasses(1);
indexclasses[0].resize(n);
for(int i=1; i<=n; ++i) {indexclasses[0][i]= i;}
PermutationAlgebra<int,int> a=general_antisymmetrizer(indexclasses,0,true);
//antisymmetrize only in the even indices
//also convert the PermutationAlgebra<int,int> to PermutationAlgebra<int,double> as needed for apply_permutation_algebra
PermutationAlgebra<int,double> b(a.size());
for(int i=0; i<a.size(); ++i) 
	{
	b[i].weight=a[i].weight;
	b[i].perm.resize(2*n);
	for(int j=1; j<=n; ++j)
		{
		b[i].perm[2*j-1] = 2*j-1;
		b[i].perm[2*j] = 2*a[i].perm[j];
		}
	}
cout <<b;

//prepare output tensor (ignoring its symmetry)
INDEXGROUP gg;
gg.number= 2*n;
gg.symmetry= 0;
gg.offset=0;
gg.range=m;
Tensor<double> y(gg);

NRVec<Tensor<double> > rhsvec(n);
for(int i=0; i<n; ++i) rhsvec[i]=x;

y.apply_permutation_algebra(rhsvec,b,false,1.,0.);

cout <<y;
}

if(0)
{
//compact SVD
NRMat<double> a;
cin >>a ;
NRMat<double> abak=a;
NRMat<double> abak2=a;
int min = a.ncols()<a.nrows()?a.ncols():a.nrows();
NRMat<double> u(a.nrows(),min),vt(min,a.ncols());
NRVec<double>s(min);
singular_decomposition(a,&u,s,&vt,0);
cout <<u;
cout <<s;
cout <<vt;
NRMat<double> sdiag(0., u.ncols(),vt.nrows()); sdiag.diagonalset(s);
cout << "Error "<<(u*sdiag*vt-abak).norm()<<endl;

}

if(0)
{
//tucker of a flat tensor
int r,n;
cin>>r>>n;
NRVec<INDEXGROUP> shape(r);
for(int i=0; i<r; ++i)
	{
	shape[i].number=1;
	shape[i].symmetry=0;
	shape[i].range=n+i;
	shape[i].offset=0;
	}
Tensor<double> x(shape);
x.randomize(1.);
cout<<x;
Tensor<double> x0(x);
x0.copyonwrite();
bool inv=true;
NRVec<NRMat<double> > dec=x.Tucker(1e-12,inv);
cout<<"Tucker\n"<<x<<endl;
cout<<dec;

Tensor<double> y = x.inverseTucker(dec,inv);
cout <<"invTucker\n"<<y;
cout <<"Error = "<<(x0-y).norm()<<endl;
}

if(0)
{
//tucker of a non-flat non-symmetric tensor
int r,n;
cin>>r>>n;
INDEXGROUP shape;
        {
        shape.number=r;
        shape.symmetry=0;
        shape.range=n;
        shape.offset=0;
        }
Tensor<double> x(shape);
x.randomize(1.);
cout<<x;
Tensor<double> x0(x);
x0.copyonwrite();
bool inv=true;
NRVec<NRMat<double> > dec=x.Tucker(1e-12,inv);
cout<<"Tucker\n"<<x<<endl;
cout<<dec;

Tensor<double> y = x.inverseTucker(dec,inv);
cout <<"invTucker\n"<<y;
x0.split_index_group(0);
cout <<"Error = "<<(x0-y).norm()<<endl;
}

if(0)
{
//tucker of a non-flat symmetric tensor
int r,n;
cin>>r>>n;
INDEXGROUP shape;
        {
        shape.number=r;
        shape.symmetry= 1;
        //shape.symmetry= -1;
        shape.range=n;
        shape.offset=0;
        }
Tensor<double> x(shape);
x.randomize(1.);
cout<<x;
Tensor<double> x0(x);
x0.copyonwrite();
bool inv=true;
NRVec<NRMat<double> > dec=x.Tucker(1e-12,inv);
cout<<"Tucker\n"<<x<<endl;
cout<<dec;

Tensor<double> y = x.inverseTucker(dec,inv);
cout <<"invTucker\n"<<y;
Tensor<double> x1=x0.flatten();
cout <<"Error = "<<(x1-y).norm()<<endl;
}


if(0)
{
int n;
cin>>n;
fourindex_dense<nosymmetry,double,int> f(n);
f.randomize(1.);
Tensor<double> t=fourindex2tensor(f);
cout <<t;
fourindex_dense<nosymmetry,double,int> ff;
tensor2fourindex(t,ff);
cout <<"Error = "<<(f-ff).norm()<<endl;
const fourindex_dense<nosymmetry,double,int> fc(f);
const Tensor<double> tc(t);
for(int i=1; i<=n; ++i) 
for(int j=1; j<=n; ++j) 
for(int k=1; k<=n; ++k) 
for(int l=1; l<=n; ++l) 
	{
	cout<< "4ind "<<i<<" "<<j<<" "<<k<<" "<<l<<" : " <<fc(i,j,k,l) <<" = tensor " <<k<<" "<<l<<" "<<i<<" "<<j<<" : "<<tc(k,l,i,j)<<endl;
	if(fc(i,j,k,l) != tc(k,l,i,j) ) laerror("operator() mismatch");
	}
}

if(0)
{
int n;
cin>>n;
fourindex_dense<twoelectronrealmullikanAB,double,int> f(n);
f.randomize(1.);
Tensor<double> t=fourindex2tensor(f);
cout <<t;
fourindex_dense<twoelectronrealmullikanAB,double,int> ff;
tensor2fourindex(t,ff);
cout <<"Error = "<<(f-ff).norm()<<endl;

const fourindex_dense<twoelectronrealmullikanAB,double,int> fc(f);
const Tensor<double> tc(t);
for(int i=1; i<=n; ++i)
for(int j=1; j<=n; ++j)
for(int k=1; k<=n; ++k)
for(int l=1; l<=n; ++l)
        {
        cout<< "4ind "<<i<<" "<<j<<" "<<k<<" "<<l<<" : " <<fc(i,j,k,l) <<" = tensor " <<k<<" "<<l<<" "<<i<<" "<<j<<" : "<<tc(k,l,i,j)<<endl;
        if(fc(i,j,k,l) != tc(k,l,i,j) ) laerror("operator() mismatch");
        if(fc(i,j,k,l) != tc(l,k,j,i) ) laerror("operator() mismatch");
        }
}

if(0)
{
int n;
cin>>n;
fourindex_dense<twoelectronrealmullikan,double,int> f(n);
f.randomize(1.);
Tensor<double> t=fourindex2tensor(f);
cout <<t;
fourindex_dense<twoelectronrealmullikan,double,int> ff;
tensor2fourindex(t,ff);
cout <<"Error = "<<(f-ff).norm()<<endl;

const fourindex_dense<twoelectronrealmullikan,double,int> fc(f);
const Tensor<double> tc(t);
for(int i=1; i<=n; ++i)
for(int j=1; j<=n; ++j)
for(int k=1; k<=n; ++k)
for(int l=1; l<=n; ++l)
        {
        cout<< "4ind "<<i<<" "<<j<<" "<<k<<" "<<l<<" : " <<fc(i,j,k,l) <<" = tensor " <<l<<" "<<k<<" "<<j<<" "<<i<<" : "<<tc(l,k,j,i)<<endl;
        if(fc(i,j,k,l) != tc(l,k,j,i) ) laerror("operator() mismatch");
        if(fc(i,j,k,l) != tc(i,j,k,l) ) laerror("operator() mismatch");
        }
}

if(0)
{
int n;
cin>>n;
fourindex_dense<T2IjAb_aces,double,int> f(n+1,n,n+3,n+2);
f.randomize(1.);
Tensor<double> t=fourindex2tensor(f);
cout <<t;
fourindex_dense<T2IjAb_aces,double,int> ff;
tensor2fourindex(t,ff);
cout <<"Error = "<<(f-ff).norm()<<endl;

const fourindex_dense<T2IjAb_aces,double,int> fc(f);
const Tensor<double> tc(t);
for(int i=1; i<=n+1; ++i)
for(int j=1; j<=n; ++j)
for(int k=1; k<=n+3; ++k)
for(int l=1; l<=n+2; ++l)
        {
        cout<< "4ind "<<i<<" "<<j<<" "<<k<<" "<<l<<" : " <<fc(i,j,k,l) <<" = tensor " <<k<<" "<<l<<" "<<i<<" "<<j<<" : "<<tc(k,l,i,j)<<endl;
        if(fc(i,j,k,l) != tc(k,l,i,j) ) laerror("operator() mismatch");
        }

}

if(0)
{
int n;
cin>>n;
fourindex_dense<T2ijab_aces,double,int> f(n,n+2);
f.randomize(1.);
Tensor<double> t=fourindex2tensor(f);
cout <<t;
fourindex_dense<T2ijab_aces,double,int> ff;
tensor2fourindex(t,ff);
cout <<"Error = "<<(f-ff).norm()<<endl;

const fourindex_dense<T2ijab_aces,double,int> fc(f);
const Tensor<double> tc(t);
for(int i=1; i<=n; ++i)
for(int j=1; j<=n; ++j)
for(int k=1; k<=n+2; ++k)
for(int l=1; l<=n+2; ++l)
        {
        cout<< "4ind "<<i<<" "<<j<<" "<<k<<" "<<l<<" : " <<fc(i,j,k,l) <<" = tensor " <<k<<" "<<l<<" "<<i<<" "<<j<<" : "<<tc(k,l,i,j)<<endl;
        if(fc(i,j,k,l) != tc(k,l,i,j) ) laerror("operator() mismatch");
        }

}

if(0)
{
int n;
cin>>n;
fourindex_dense<antisymtwoelectronrealdiracAB,double,int> f(n);
f.randomize(1.);
Tensor<double> t=fourindex2tensor(f);
cout <<t;
fourindex_dense<antisymtwoelectronrealdiracAB,double,int> ff;
tensor2fourindex(t,ff);
cout <<"Error = "<<(f-ff).norm()<<endl;

const fourindex_dense<antisymtwoelectronrealdiracAB,double,int> fc(f);
const Tensor<double> tc(t);
for(int i=1; i<=n; ++i)
for(int j=1; j<=n; ++j)
for(int k=1; k<=n; ++k)
for(int l=1; l<=n; ++l)
        {
        cout<< "4ind "<<i<<" "<<j<<" "<<k<<" "<<l<<" : " <<fc(i,j,k,l) <<" = tensor " <<k<<" "<<l<<" "<<i<<" "<<j<<" : "<<tc(k,l,i,j)<<endl;
       if(fc(i,j,k,l) != tc(k,l,i,j) ) laerror("operator() mismatch");
       if(fc(i,j,k,l) != tc(i,j,k,l) ) laerror("operator() mismatch");
        }
}


if(0)
{
int n;
cin>>n;
fourindex_dense<antisymtwoelectronrealdirac,double,int> f(n);
f.randomize(1.);
Tensor<double> t=fourindex2tensor(f);
cout <<t;
fourindex_dense<antisymtwoelectronrealdirac,double,int> ff;
tensor2fourindex(t,ff);
cout <<"Error = "<<(f-ff).norm()<<endl;

const fourindex_dense<antisymtwoelectronrealdirac,double,int> fc(f);
const Tensor<double> tc(t);
for(int i=1; i<=n; ++i)
for(int j=1; j<=n; ++j)
for(int k=1; k<=n; ++k)
for(int l=1; l<=n; ++l)
        {
        cout<< "4ind "<<i<<" "<<j<<" "<<k<<" "<<l<<" : " <<fc(i,j,k,l) <<" = tensor " <<k<<" "<<l<<" "<<i<<" "<<j<<" : "<<tc(k,l,i,j)<<endl;
       if(fc(i,j,k,l) != tc(k,l,i,j) ) laerror("operator() mismatch");
       if(fc(i,j,k,l) != tc(i,j,k,l) ) laerror("operator() mismatch");
        }

}

if(0)
{
//tensor lhs operator() and signed pointer
int n;
cin >>n;
INDEXGROUP shape;
        {
        shape.number=3;
        shape.symmetry= -1;
        shape.range=n;
        shape.offset=0;
        }
Tensor<double> t(shape);
t.clear();
//INDEXNAME list[3]={"i1","i2","i3"}; t.names=list;
//t.names= NRVec<INDEXNAME>({"i1","i2","i3"}); //does not compile
t.defaultnames();
for(int i=0; i<n; ++i)
for(int j=0; j<n; ++j)
for(int k=0; k<n; ++k)
	{
	//cout <<t(i,j,k)<<endl;
	if(i!=j && i!=k &&j!=k) t.lhs(i,j,k) = 10.*random()/RAND_MAX;
	}
cout <<t;
Tensor<double> t2=t;
for(int i=0; i<n; ++i)
for(int j=0; j<n; ++j)
for(int k=0; k<n; ++k)
        {
        cout <<(t2(i,j,k)+t2(j,k,i)+t2(k,i,j)-t2(j,i,k)-t2(i,k,j)-t2(k,j,i))-6*t(i,j,k)<<endl;
        }

cout<<t2;
}

if(0)
{
//scalar as trivial tensor rank 0 case
Tensor<double> t(2.),u(3.);
cout <<t<<endl;
SUPERINDEX I;
FLATINDEX J;
cout <<t(I)<<endl;
cout <<u(J)<<endl;
cout <<t+u<<endl;
cout <<t*u<<endl;
cout <<t.dot(u)<<endl;
}


if(0)
{
//check full constractions
int r,n;
cin>>r>>n;
INDEXGROUP shape;
        {
        shape.number=r;
        //shape.symmetry= 0;
        shape.symmetry= -1;
        shape.range=n;
        shape.offset=0;
        }
Tensor<double> x(shape); x.randomize(1.);
Tensor<double> xf=x.flatten();
Tensor<double> y(shape); y.randomize(1.);
Tensor<double> yf=y.flatten();

Tensor<double> z = x.groupcontraction(0,y,0,1,false,true);
INDEXLIST cl(r);
for(int i=0; i<r; ++i) cl[i]={i,0};
Tensor<double> zf = xf.contractions(cl,yf,cl,1,false,true);

cout <<x.dot(y) <<" "<< xf.dot(yf)<< " "<<z<<" "<<zf<<endl;
}


if(0)
{
//check symmetrizer/antisymmetrizer with no remaining indices
int r,n,sym;
cin>>r>>n>>sym;
INDEXGROUP shape;
        {
        shape.number=r;
        shape.symmetry= sym;
        shape.range=n;
        shape.offset=0;
        }
Tensor<double> x(shape); x.randomize(1.);
//cout <<x;
Tensor<double> xf=x.flatten();

INDEXLIST il(r);
for(int i=0; i<r; ++i) il[i]= {i,0};
Tensor<double> xx = xf.merge_indices(il,sym);
//cout <<xx;
cout <<"Error = "<<(xx-x).norm()<<endl;

}


if(0)
{
//check symmetrizer/antisymmetrizer in general case
int r,n,sym;
cin>>r>>n>>sym;
NRVec<INDEXGROUP> shape(3);
	shape[0].number=2; 
        shape[0].symmetry=0;
        shape[0].range=n+1;
        shape[0].offset=0;

        shape[1].number=r;
        shape[1].symmetry= sym;
        shape[1].range=n;
        shape[1].offset=0;

        shape[2].number=2;
        shape[2].symmetry=0;
        shape[2].range=n+2;
        shape[2].offset=0;


Tensor<double> x(shape); x.randomize(1.);
x.defaultnames();
cout <<"x= "<<x.shape << " "<<x.names<<endl;
Tensor<double> xf=x.flatten(1);
cout <<"xf= "<<xf.shape << " "<<xf.names<<endl;
Tensor<double> xxx=x.unwind_index_group(1);
cout <<"xxx= "<<xxx.shape<<" "<<xxx.names<<endl;

INDEXLIST il(r);
for(int i=0; i<r; ++i) il[i]= {1+i,0};
Tensor<double> xx = xf.merge_indices(il,sym);
cout <<"xx = "<<xx.shape<< " "<<xx.names<<endl;
cout <<"Error = "<<(xx-xxx).norm()<<endl;
}


if(0)
{
int r=4;
int n=3;
NRVec<INDEXGROUP> s(r);
for(int i=0; i<r; ++i)
	{
	s[i].number=1;
	s[i].symmetry=0;
	s[i].range=n;
	s[i].offset=0;
	}
s[0].range ++;
s[3].range+=2;
Tensor<double> x(s); x.randomize(1.);
x.defaultnames();
INDEX i1={1,0};
INDEX i2={2,0};
Tensor<double> xc=x.innercontraction(i1,i2);
double e=0;
for(int i=0;i<n+1;++i) for(int j=0;j<n+2;++j)
	{
	double s=0;
	for(int k=0; k<n; ++k) s+= x(i,k,k,j);
	e += abs(s-xc(i,j));
	}
cout <<"Error= "<<e<<endl;
}

if(0)
{
int r=4;
int n=5;
NRVec<INDEXGROUP> sh(r);
for(int i=0; i<r; ++i)
	{
	sh[i].number=1;
	sh[i].symmetry=0;
	sh[i].range=n;
	sh[i].offset=0;
	}
Tensor<double> x(sh); x.randomize(1.);
x.defaultnames();
INDEX i0={0,0};
INDEX i1={1,0};
INDEX i2={2,0};
INDEX i3={3,0};
NRVec<INDEX> il1({i1,i2});
NRVec<INDEX> il2({i0,i3});
Tensor<double> xc=x.innercontraction(il1,il2);
double s=0;
for(int k=0; k<n; ++k) 
	for(int l=0; l<n; ++l) 
		s+= x(k,k,l,l);
Tensor<double> ss(s);
cout <<"Error= "<<ss-xc<<endl;
}

if(0)
{
int r=1;
int n=5;
NRVec<INDEXGROUP> sh(r);
for(int i=0; i<r; ++i)
        {
        sh[i].number=1;
        sh[i].symmetry=0;
        sh[i].range=n;
        sh[i].offset=0;
        }
Tensor<double> x(sh); x.randomize(1.);
Tensor<double> s1(2.);
Tensor<double> s2(3.);
cout <<s1*x<<endl;
cout <<x*s1<<endl;
cout<<s1*s2<<endl;
}

if(0)
{
int r;
int n;
cin>>r>>n;
NRVec<INDEXGROUP> s(r);
for(int i=0; i<r; ++i)
        {
        s[i].number=1;
        s[i].symmetry=0;
        s[i].range=n;
        s[i].offset=0;
        }
Tensor<double> x(s); x.randomize(1.);
x.defaultnames();
NRVec<INDEXNAME> names(r);
NRPerm<int> p(r); p.randomize();
for(int i=0; i<r; ++i) sprintf(names[i].name,"i%03d",p[i+1]-1);
cout <<"requested index order = "<<names<<endl;
Tensor<double> y = x.permute_index_groups(names);
cout<<"resulting index order = "<<y.names<<endl;
}


if(0)
{
int nn;
cin>>nn;
int r=4;
NRVec<INDEXGROUP> s(r);
for(int i=0; i<r; ++i)
        {
        s[i].number=1;
        s[i].symmetry=0;
        s[i].range=nn;
        s[i].offset=0;
        }
Tensor<double> x(s); x.randomize(1.);
INDEXNAME xlist[] = {"i","j","k","l"};
x.names=NRVec<INDEXNAME>(xlist);
Tensor<double> y(s); y.randomize(1.);
INDEXNAME ylist[] = {"m","n","j","i"};
y.names=NRVec<INDEXNAME>(ylist);

Tensor<double>z(s); z.clear();
INDEXNAME zlist[] = {"m","n","k","l"};
z.names=NRVec<INDEXNAME>(zlist);
Tensor<double>zz(z);

INDEX i1[]={{0,0},{1,0}};
INDEX i2[]={{3,0},{2,0}};
NRVec<INDEX> il1(i1);
NRVec<INDEX> il2(i2);
Tensor<double> zzz = x.contractions(il1,y,il2,1,false,false);
//cout <<"zzz names = "<<zzz.names<<endl;

z.add_permuted_contractions("",x,y,1,0,false,false);

zz.copyonwrite();
for(int k=0; k<nn; ++k) for(int l=0; l<nn; ++l) for(int m=0; m<nn; ++m) for(int n=0; n<nn; ++n)
	{
	double s=0;
	for(int i=0; i<nn; ++i) for(int j=0; j<nn; ++j) s += x(i,j,k,l)*y(m,n,j,i);
	zz.lhs(m,n,k,l) = s;
	//cout <<"test "<<k<<" "<<l<<" "<<m<<" "<<n<<" "<<zz(k,l,m,n)<<" "<<zzz(m,n,k,l)<< " : "<<z(m,n,k,l) <<endl;
	}

cout <<"Error = "<<(z-zz).norm()<<endl;
}

if(0)
{
int nn;
cin>>nn;
int r=4;
NRVec<INDEXGROUP> s(r);
for(int i=0; i<r; ++i)
        {
        s[i].number=1;
        s[i].symmetry=0;
        s[i].range=nn;
        s[i].offset=0;
        }
Tensor<double> x(s); x.randomize(1.);
INDEXNAME xlist[] = {"i","j","k","l"};
x.names=NRVec<INDEXNAME>(xlist);
Tensor<double> y(s); y.randomize(1.);
INDEXNAME ylist[] = {"n","m","j","i"};
y.names=NRVec<INDEXNAME>(ylist);

Tensor<double>z(s); z.clear();
INDEXNAME zlist[] = {"k","l","m","n"};
z.names=NRVec<INDEXNAME>(zlist);
Tensor<double>zz(z);

INDEX i1[]={{0,0},{1,0}};
INDEX i2[]={{3,0},{2,0}};
NRVec<INDEX> il1(i1);
NRVec<INDEX> il2(i2);
Tensor<double> zzz = x.contractions(il1,y,il2,1,false,false);
//cout <<"zzz names = "<<zzz.names<<endl;

z.add_permuted_contractions("",x,y,1,0,false,false);

zz.copyonwrite();
for(int k=0; k<nn; ++k) for(int l=0; l<nn; ++l) for(int m=0; m<nn; ++m) for(int n=0; n<nn; ++n)
	{
	double s=0;
	for(int i=0; i<nn; ++i) for(int j=0; j<nn; ++j) s += x(i,j,k,l)*y(n,m,j,i);
	zz.lhs(k,l,m,n) = s;
	//cout <<"test "<<k<<" "<<l<<" "<<m<<" "<<n<<" "<<zz(k,l,m,n)<<" "<<zzz(n,m,k,l)<< " : "<<z(k,l,m,n) <<endl;
	}

cout <<"Error = "<<(z-zz).norm()<<endl;
}

if(0)
{
int nn;
cin>>nn;
int r=4;
NRVec<INDEXGROUP> s(r);
for(int i=0; i<r; ++i)
        {
        s[i].number=1;
        s[i].symmetry=0;
        s[i].range=nn;
        s[i].offset=0;
        }
Tensor<double> x(s); x.randomize(1.);
INDEXNAME xlist[] = {"i","j","k","l"};
x.names=NRVec<INDEXNAME>(xlist);
Tensor<double> y(s); y.randomize(1.);
INDEXNAME ylist[] = {"n","m","j","i"};
y.names=NRVec<INDEXNAME>(ylist);

Tensor<double>z(s); z.clear();
INDEXNAME zlist[] = {"k","l","m","n"};
z.names=NRVec<INDEXNAME>(zlist);
Tensor<double>zz(z);


z.add_permuted_contractions("k/l,m",x,y,1,0,false,false);

zz.copyonwrite();
for(int k=0; k<nn; ++k) for(int l=0; l<nn; ++l) for(int m=0; m<nn; ++m) for(int n=0; n<nn; ++n)
	{
	double s=0;
	for(int i=0; i<nn; ++i) for(int j=0; j<nn; ++j) s += x(i,j,k,l)*y(n,m,j,i);
	zz.lhs(k,l,m,n) = s;
	}

Tensor<double> zzz(s);
for(int k=0; k<nn; ++k) for(int l=0; l<nn; ++l) for(int m=0; m<nn; ++m) for(int n=0; n<nn; ++n)
	{
	zzz.lhs(k,l,m,n) = (zz(k,l,m,n)-zz(l,k,m,n)+zz(m,k,l,n));
	}

cout <<"Error = "<<(z-zzz).norm()<<endl;

}

if(0)
{
//check symmetrizer/antisymmetrizer in general case
int r,n,sym;
cin>>r>>n>>sym;
NRVec<INDEXGROUP> shape(3);
	shape[0].number=2; 
        shape[0].symmetry=0;
        shape[0].range=n+1;
        shape[0].offset=0;

        shape[1].number=r;
        shape[1].symmetry= sym;
        shape[1].range=n;
        shape[1].offset=0;

        shape[2].number=2;
        shape[2].symmetry=0;
        shape[2].range=n+2;
        shape[2].offset=0;


Tensor<complex<double> > x(shape); x.randomize(1.);
x.defaultnames();
cout <<"x= "<<x.shape << " "<<x.names<<endl;
Tensor<complex<double> > xf=x.flatten(1);
cout <<"xf= "<<xf.shape << " "<<xf.names<<endl;
Tensor<complex<double> > xxx=x.unwind_index_group(1);
cout <<"xxx= "<<xxx.shape<<" "<<xxx.names<<endl;

INDEXLIST il(r);
for(int i=0; i<r; ++i) il[i]= {1+i,0};
Tensor<complex<double> > xx = xf.merge_indices(il,sym);
cout <<"xx = "<<xx.shape<< " "<<xx.names<<endl;
cout <<"Error = "<<(xx-xxx).norm()<<endl;
}

if(0)
{
int nn;
cin>>nn;
int r=4;
NRVec<INDEXGROUP> s(r);
for(int i=0; i<r; ++i)
        {
        s[i].number=1;
        s[i].symmetry=0;
        s[i].range=nn;
        s[i].offset=0;
        }
Tensor<complex<double> > x(s); x.randomize(1.);
INDEXNAME xlist[] = {"i","j","k","l"};
x.names=NRVec<INDEXNAME>(xlist);
Tensor<complex<double> > y(s); y.randomize(1.);
INDEXNAME ylist[] = {"n","m","j","i"};
y.names=NRVec<INDEXNAME>(ylist);

Tensor<complex<double> >z(s); z.clear();
INDEXNAME zlist[] = {"k","l","m","n"};
z.names=NRVec<INDEXNAME>(zlist);
Tensor<complex<double> >zz(z);


z.add_permuted_contractions("k/l,m",x,y,1,0,false,false);

zz.copyonwrite();
for(int k=0; k<nn; ++k) for(int l=0; l<nn; ++l) for(int m=0; m<nn; ++m) for(int n=0; n<nn; ++n)
	{
	complex<double>  s=0;
	for(int i=0; i<nn; ++i) for(int j=0; j<nn; ++j) s += x(i,j,k,l)*y(n,m,j,i);
	zz.lhs(k,l,m,n) = s;
	}

Tensor<complex<double> > zzz(s);
for(int k=0; k<nn; ++k) for(int l=0; l<nn; ++l) for(int m=0; m<nn; ++m) for(int n=0; n<nn; ++n)
	{
	zzz.lhs(k,l,m,n) = (zz(k,l,m,n)-zz(l,k,m,n)+zz(m,k,l,n));
	}

cout <<"Error = "<<(z-zzz).norm()<<endl;

}

if(0)
{
//for profiling and timing
int nn;
cin>>nn;
int r=4;
NRVec<INDEXGROUP> s(r);
for(int i=0; i<r; ++i)
        {
        s[i].number=1;
        s[i].symmetry=0;
        s[i].range=nn;
        s[i].offset=0;
        }
Tensor<double> x(s); x.randomize(1.);
INDEXNAME xlist[] = {"i","j","k","l"};
x.names=NRVec<INDEXNAME>(xlist);
Tensor<double> y(s); y.randomize(1.);
INDEXNAME ylist[] = {"n","m","j","i"};
y.names=NRVec<INDEXNAME>(ylist);

Tensor<double>z(s); z.clear();
INDEXNAME zlist[] = {"k","l","m","n"};
z.names=NRVec<INDEXNAME>(zlist);

z.add_permuted_contractions("k/l,m",x,y,1,0,false,false);

cout <<z.norm()<<endl;

}

if(0)
{
//tucker test order
int r,n;
bool inv;
cin>>r>>n>>inv;
NRVec<INDEXGROUP> shape(r);
for(int i=0; i<r; ++i)
	{
	shape[i].number=1;
	shape[i].symmetry=0;
	shape[i].range=n+i;
	shape[i].offset=0;
	}
Tensor<double> x(shape);
x.randomize(1.);
x.defaultnames();
cout<<x;
Tensor<double> x0(x);
x0.copyonwrite();
NRVec<NRMat<double> > dec=x.Tucker(1e-12,inv);
cout<<"Tucker\n"<<x<<endl;
cout<<dec;

Tensor<double> y = x.inverseTucker(dec,inv);
cout <<"invTucker\n"<<y;
cout <<"Error = "<<(x0-y).norm()<<endl;

if(inv==false)
	{
	Tensor<double> z = x.linear_transform(dec);
	cout <<"Error2 = "<<(x0-z).norm()<<endl;
	}
}


if(0)
{
//test linear transform
int r=3;
int n,sym;
cin>>n>>sym;
NRVec<INDEXGROUP> shape(2);
        {
        shape[0].number=r;
        shape[0].symmetry=sym;
        shape[0].range=n;
        shape[0].offset=0;
        shape[1].number=1;
        shape[1].symmetry=0;
        shape[1].range=n;
        shape[1].offset=0;

        }
Tensor<double> x(shape);
x.randomize(1.);
NRVec<NRMat<double> > t(2);
t[0].resize(n+2,n); t[0].randomize(1.);
t[1].resize(n+2,n); t[1].randomize(1.);

Tensor<double> xt=x.linear_transform(t);
shape.copyonwrite();
shape[0].range=n+2;
shape[1].range=n+2;
Tensor<double> y(shape);
//this is the most stupid way to compute the transform ;-)
for(int i=0; i<n+2; ++i) for(int j=0; j<n+2; ++j) for(int k=0; k<n+2; ++k) for(int l=0; l<n+2; ++l)
	{
	y.lhs(i,j,k,l)=0;
	for(int ii=0; ii<n; ++ii) for(int jj=0; jj<n; ++jj) for(int kk=0; kk<n; ++kk) for(int ll=0; ll<n; ++ll)
		y.lhs(i,j,k,l) += x(ii,jj,kk,ll) * t[0](i,ii) * t[0](j,jj) * t[0](k,kk) * t[1](l,ll) ;
	}
cout <<"Error = "<<(xt-y).norm()<<endl;

}

if(0)
{
int n,m;
bool which;
cin>>n >>m >>which;
NRSMat<double> a(n);
NRVec<double> rr(n);

for(int i=0;i<n;++i) for(int j=0;j<=i;++j)
        {
        a(i,j)= RANDDOUBLE();
	if(i==j) a(i,i)+= .5*(i-n*.5);
        }

NRSMat<double> aa;
NRMat<double> vv(n,n);
aa=a; diagonalize(aa,rr,&vv);
NRVec<double> r(m);
NRVec<double> *eivecs = new NRVec<double>[m];
cout <<"Exact energies " <<rr<<endl;

if(which) lanczos(a,r,eivecs,NULL,m,1,1e-6,1,200,300);
else davidson(a,r,eivecs,NULL,m,1,1e-6,1,200,300);
cout <<"Iterative energies " <<r;
cout <<"Eigenvectors compare:\n";
for(int i=0; i<m; ++i)
        {
        cout <<eivecs[i];
        for(int j=0; j<n;++j) cout <<vv[j][i]<<" ";
        cout <<endl;
        }

}

if(0)
{
int n,m;
bool which;
cin>>n >>m>>which ;
NRSMat<complex<double> > a(n);
a.randomize(.1);

for(int i=0;i<n;++i)
        {
	a(i,i)=  RANDDOUBLE() +  .5*(i-n);
        }
//cout <<"test matrix = "<<a;

NRVec<double> rr(n);
NRSMat<complex<double> > aa;
NRMat<complex<double> > vv(n,n);
aa=a; diagonalize(aa,rr,&vv);
cout <<"Exact energies "<<rr;

NRVec<complex<double> > r(m);
NRVec<complex<double> > *eivecs = new NRVec<complex<double> >[m];
if(which) lanczos(a,r,eivecs,NULL,m,true,1e-5,true,10*n,n);
else davidson(a,r,eivecs,NULL,m,true,1e-5,true,10*n,n);

cout <<"Davidson/Lanczos energies " <<r;
cout <<"Exact energies "<<rr;

cout <<"Eigenvectors compare:\n";
for(int i=0; i<m; ++i) 
	{
	cout <<eivecs[i];
	for(int j=0; j<n;++j) cout <<vv[j][i]<<" ";
	cout <<endl;
	}

}

if(0)
{
int r,n,sym;
cin>>r>>n>>sym;
NRVec<INDEXGROUP> shape(3);
	shape[0].number=2; 
        shape[0].symmetry=0;
        shape[0].range=n+1;
        shape[0].offset=0;

        shape[1].number=r;
        shape[1].symmetry= sym;
        shape[1].range=n;
        shape[1].offset=0;

        shape[2].number=2;
        shape[2].symmetry=0;
        shape[2].range=n+2;
        shape[2].offset=0;


Tensor<double> x(shape); x.randomize(1.);
x.defaultnames();
cout <<"x= "<<x.shape << " "<<x.names<<endl;

cout <<"indexmatrix of x = "<<x.indexmatrix();

NRVec<INDEXGROUP> yshape(2);
        yshape[0].number=1; 
        yshape[0].symmetry=0;
        yshape[0].range=n;
        yshape[0].offset=0;
        
        yshape[1].number=1; 
        yshape[1].symmetry= 0;
        yshape[1].range=n+3;
        yshape[1].offset=0;

Tensor<double> y(yshape); y.randomize(1.);

INDEX posit(1,0);
//Tensor<double> z=x.unwind_index(1,1);
//Tensor<double> z=x.contraction(INDEX(1,1),y,INDEX(0,0),1,false,false);
Tensor<double> z=x.linear_transform(1,y);

cout <<z.shape;

//check


}

#undef sparsity
#define sparsity (n*2)
if(0)
{
int n,m;
cin >>n>>m;
	SemiSparseMat<double> aa(n,n);
	aa.setsymmetric();
	for(int i=0; i<sparsity;i++) aa.add(randind(n),randind(n),RANDDOUBLE());
	for(int i=0; i<n; ++i) aa.add(i,i,500*RANDDOUBLE());
NRVec<double> r(m);
davidson(aa,r,(NRVec<double> *)NULL,"eivecs",m,1,1e-5,0,300,300);
cout <<r;
if(n<=20)
	{
	cout<<aa;
	NRMat<double> a(aa);
	NRVec<double> b(n);
	cout <<a;
	diagonalize(a,b);
	cout <<a;
	cout <<b;

	}
}

if(0)
{
int n,m;
cin>> n>>m;
NRMat<double> a(n,m);
a.randomize(1.);
NRMat<double> b = explicit_matrix<double,NRMat<double> >(a);
cout <<"Error = "<<(a-b).norm()<<endl;
}

if(0)
{
int m;
int which;
cin>>m >>which;
cout <<"here\n";
NRSMat<double> a;
cin>>a;
int n=a.nrows();
NRVec<double> rr(n);

NRSMat<double> aa(a);
NRMat<double> vv(n,n);
diagonalize(aa,rr,&vv);
NRVec<double> r(m);
NRVec<double> *eivecs = new NRVec<double>[m];
cout <<"Exact energies " <<rr<<endl;

if(which) lanczos(a,r,eivecs,NULL,m,1,1e-6,1,500,500,randomguess);
else davidson(a,r,eivecs,NULL,m,1,1e-6,1,500,500,randomguess);
cout <<"Iterative energies " <<r;
cout <<"Eigenvectors compare:\n";
for(int i=0; i<m; ++i)
        {
        cout <<eivecs[i];
        for(int j=0; j<n;++j) cout <<vv[j][i]<<" ";
        cout <<endl;
        }

}

if(0) //davidson for a non-symmetric matrix: complex pairs (complex eivals), left eigenvectors (trans), complex non-hermitean matrix
{
int n,m;
cin>>n >>m;
NRMat<double> a(n,n);
a.randomize(0.03);
for(int i=0; i<n; ++i) a(i,i)= 0.5*i;
a(0,0)= -1; a(1,1)= -1; a(0,1)= 0.5; a(1,0)= -0.5; //the lowest eigenvalues are a complex pair
{
NRMat<double> tmp(a);
NRVec<double> wr(n),wi(n);
gdiagonalize(tmp,wr,wi,(NRMat<double> *)NULL,(NRMat<double> *)NULL,1,0,1);
cout <<"Exact eigenvalues (re,im)\n";
for(int i=0; i<m+2; ++i) cout <<wr[i]<<" "<<wi[i]<<endl;
}
NRVec<double> *eivecs = new NRVec<double>[m];
NRVec<double> r(m);
davidson(a,r,eivecs,NULL,m,0,1e-8,1,1000,300);
cout <<"Real eivals, complex pairs are skipped "<<r;
NRVec<complex<double> > rc(m);
for(int t=0; t<2; ++t) //right and left eigenvectors
	{
	const char trans= t?'t':'n';
	davidson(a,rc,eivecs,NULL,m,0,1e-8,1,1000,300,(void (*)(NRVec<double> &))NULL,(const double *)NULL,trans);
	cout <<"Complex eivals, trans "<<trans<<" "<<rc;
	for(int i=0; i<m; ++i)
		{
		NRVec<double> x(n);
		a.gemv(0.,x,trans,1.,eivecs[i]);
		x.axpy(-rc[i].real(),eivecs[i]);
		if(rc[i].imag()>0 && i+1<m) x.axpy(rc[i].imag(),eivecs[i+1]); //A u - a u + b v
		if(rc[i].imag()<0) x.axpy(rc[i].imag(),eivecs[i-1]); //A v - a v - b u
		cout <<"root "<<i<<" residual norm "<<x.norm()<<endl; //not small for u of a pair cut by m
		}
	}
NRMat<complex<double> > c(n,n);
c.randomize(0.03);
for(int i=0; i<n; ++i) c(i,i)= complex<double>(0.5*i,0.3*sin(1.*i));
NRVec<complex<double> > *ceivecs = new NRVec<complex<double> >[m];
davidson(c,rc,ceivecs,NULL,m,0,1e-8,1,1000,300);
cout <<"Complex non-hermitean matrix "<<rc;
for(int i=0; i<m; ++i)
	{
	NRVec<complex<double> > x= c*ceivecs[i];
	x.axpy(-rc[i],ceivecs[i]);
	cout <<"root "<<i<<" residual norm "<<x.norm()<<endl;
	}
NRSMat<complex<double> > h(n);
h.randomize(0.03);
for(int i=0; i<n; ++i) h(i,i)= 0.5*i;
lanczos(h,r,ceivecs,NULL,m,0,1e-8,1,1000,300); //real eivals of a complex hermitean matrix
cout <<"Lanczos, complex hermitean matrix, real eivals "<<r;
davidson(h,r,ceivecs,NULL,m,0,1e-8,1,1000,300);
cout <<"Davidson, the same "<<r;
}

if(0) //block_davidson for symmetric and hermitean matrices compared with dense diagonalization
{
int n,m,blocksize;
cin>>n >>m >>blocksize;
NRSMat<double> a(n);
a.randomize(0.05);
for(int i=0; i<n; ++i) a(i,i)= 0.5*i;
NRVec<double> rr(n);
{
NRSMat<double> aa(a);
diagonalize(aa,rr,(NRMat<double> *)NULL);
}
NRVec<double> r(m);
NRVec<double> *eivecs = new NRVec<double>[m];
block_davidson(a,r,eivecs,NULL,m,1,1e-8,1,1000,300,NULL,(const double *)NULL,'n',blocksize);
cout <<"Eigenvalue errors "<<r-rr.subvector(0,m-1);
for(int i=0; i<m; ++i)
	{
	NRVec<double> x(n);
	a.gemv(0.,x,'n',1.,eivecs[i]);
	x.axpy(-r[i],eivecs[i]);
	cout <<"root "<<i<<" residual norm "<<x.norm()<<endl;
	}

//start vectors from a lambda with its own data, vectors in scratch files, restarts
double mix=0.1;
block_davidson(a,r,eivecs,NULL,m,0,1e-8,0,1000,3*m,[&](NRVec<double> &v, int i){v=0; v[i]=1; v[i+1]=mix;},(const double *)NULL,'n',blocksize);
cout <<"Lambda guess, out of core, restarts: eigenvalue errors "<<r-rr.subvector(0,m-1);

//roots closest to a target inside the spectrum
{
const double target=rr[n/3]+0.01;
NRVec<double> key(n);
for(int i=0; i<n; ++i) key[i]=abs(rr[i]-target);
NRPerm<int> p(n);
key.sort(0,p);
block_davidson(a,r,eivecs,NULL,m,0,1e-8,1,1000,300,NULL,&target,'n',blocksize);
for(int i=0; i<m; ++i) cout <<"target root "<<i<<" "<<r[i]<<" exact "<<rr[p[i+1]-1]<<endl;
}

//a matrix class with the block gemv (vectors as rows), which is detected and used: see the first lines of the output
struct blockmat
	{
	NRSMat<double> a;
	int nrows() const {return a.nrows();}
	int ncols() const {return a.ncols();}
	bool issymmetric() const {return true;}
	const double *diagonalof(NRVec<double> &r, const bool divide=0, bool cache=false) const {return a.diagonalof(r,divide,cache);}
	void gemv(const double beta, NRVec<double> &r, const char trans, const double alpha, const NRVec<double> &x) const {a.gemv(beta,r,trans,alpha,x);}
	void gemv(const double beta, NRMat<double> &r, const char trans, const double alpha, const NRMat<double> &x) const {r.gemm(beta,x,'n',NRMat<double>(a),'t',alpha);}
	};
blockmat b;
b.a=a;
block_davidson(b,r,eivecs,NULL,m,1,1e-8,1,1000,300,NULL,(const double *)NULL,'n',blocksize);
cout <<"Block gemv: eigenvalue errors "<<r-rr.subvector(0,m-1);

//complex hermitean matrix with a real vector of eigenvalues
NRSMat<complex<double> > h(n);
h.randomize(0.05);
for(int i=0; i<n; ++i) h(i,i)= 0.5*i;
{
NRSMat<complex<double> > hh(h);
diagonalize(hh,rr,(NRMat<complex<double> > *)NULL);
}
NRVec<complex<double> > *ceivecs = new NRVec<complex<double> >[m];
block_davidson(h,r,ceivecs,NULL,m,0,1e-8,1,1000,300,NULL,(const double *)NULL,'n',blocksize);
cout <<"Complex hermitean: eigenvalue errors "<<r-rr.subvector(0,m-1);
}

if(0) //block_davidson for non-symmetric and non-hermitean matrices compared with dense diagonalization
{
int n,m,blocksize;
cin>>n >>m >>blocksize;
NRMat<double> a(n,n);
a.randomize(0.03);
for(int i=0; i<n; ++i) a(i,i)= 0.5*i;
a(0,0)= -1; a(1,1)= -1; a(0,1)= 0.5; a(1,0)= -0.5; //the lowest eigenvalues are a complex pair
a(6,6)= 2.75; a(7,7)= 2.75; a(6,7)= 0.2; a(7,6)= -0.2; //another pair
NRVec<double> wr(n),wi(n);
{
NRMat<double> tmp(a);
gdiagonalize(tmp,wr,wi,(NRMat<double> *)NULL,(NRMat<double> *)NULL,1,0,1);
cout <<"Exact eigenvalues (re,im)\n";
for(int i=0; i<m+4; ++i) cout <<wr[i]<<" "<<wi[i]<<endl;
}
NRVec<double> *eivecs = new NRVec<double>[m];
NRVec<double> r(m);
block_davidson(a,r,eivecs,NULL,m,0,1e-8,1,1000,300,NULL,(const double *)NULL,'n',blocksize);
cout <<"Real eivals, the complex pairs are converged but not returned "<<r;
for(int i=0; i<m; ++i)
	{
	NRVec<double> x(n);
	a.gemv(0.,x,'n',1.,eivecs[i]);
	x.axpy(-r[i],eivecs[i]);
	cout <<"root "<<i<<" residual norm "<<x.norm()<<endl;
	}
NRVec<complex<double> > rc(m);
for(int t=0; t<3; ++t) //right and left eigenvectors in memory, right ones with restarts and scratch files
	{
	const char trans= t==1?'t':'n';
	block_davidson(a,rc,eivecs,NULL,m,0,1e-8,t<2,3000,t<2?300:3*m,NULL,(const double *)NULL,trans,blocksize);
	cout <<"Complex eivals, trans "<<trans<<(t<2?" ":" restarts, out of core ")<<rc;
	for(int i=0; i<m; ++i)
		{
		NRVec<double> x(n);
		a.gemv(0.,x,trans,1.,eivecs[i]);
		x.axpy(-rc[i].real(),eivecs[i]);
		if(rc[i].imag()>0 && i+1<m) x.axpy(rc[i].imag(),eivecs[i+1]); //A u - a u + b v
		if(rc[i].imag()<0) x.axpy(rc[i].imag(),eivecs[i-1]); //A v - a v - b u
		cout <<"root "<<i<<" residual norm "<<x.norm()<<endl; //not small for u of a pair cut by m
		}
	}
NRMat<complex<double> > c(n,n);
c.randomize(0.03);
for(int i=0; i<n; ++i) c(i,i)= complex<double>(0.5*i,0.3*sin(1.*i));
NRVec<complex<double> > *ceivecs = new NRVec<complex<double> >[m];
block_davidson(c,rc,ceivecs,NULL,m,0,1e-8,1,1000,300,NULL,(const double *)NULL,'n',blocksize);
cout <<"Complex non-hermitean matrix "<<rc;
for(int i=0; i<m; ++i)
	{
	NRVec<complex<double> > x= c*ceivecs[i];
	x.axpy(-rc[i],ceivecs[i]);
	cout <<"root "<<i<<" residual norm "<<x.norm()<<endl;
	}
}

if(0) //block_lanczos compared with dense diagonalization
{
int n,m,blocksize;
cin>>n >>m >>blocksize;
NRSMat<double> a(n);
a.randomize(0.05);
for(int i=0; i<n; ++i) a(i,i)= 0.5*i;
NRVec<double> rr(n);
{
NRSMat<double> aa(a);
diagonalize(aa,rr,(NRMat<double> *)NULL);
}
NRVec<double> r(m);
NRVec<double> *eivecs = new NRVec<double>[m];
block_lanczos(a,r,eivecs,NULL,m,1,1e-8,1,3000,200,NULL,(const double *)NULL,'n',blocksize);
cout <<"Eigenvalue errors "<<r-rr.subvector(0,m-1);
for(int i=0; i<m; ++i)
	{
	NRVec<double> x(n);
	a.gemv(0.,x,'n',1.,eivecs[i]);
	x.axpy(-r[i],eivecs[i]);
	cout <<"root "<<i<<" residual norm "<<x.norm()<<endl;
	}
block_lanczos(a,r,eivecs,NULL,m,0,1e-8,0,10000,4*m+2*blocksize,NULL,(const double *)NULL,'n',blocksize);
cout <<"Out of core, restarts: eigenvalue errors "<<r-rr.subvector(0,m-1);

//doubly degenerate eigenvalues (two equal diagonal blocks) need a block of at least two vectors
{
const int h=n/2;
NRSMat<double> d(2*h);
d=0.;
const NRSMat<double> &ca=a;
for(int i=0; i<h; ++i) for(int j=0; j<=i; ++j) {d(i,j)=ca(i,j); d(h+i,h+j)=ca(i,j);}
NRVec<double> dd(2*h);
{
NRSMat<double> tmp(d);
diagonalize(tmp,dd,(NRMat<double> *)NULL);
}
for(int bs=1; bs<=2; ++bs)
	{
	block_lanczos(d,r,eivecs,NULL,m,0,1e-8,1,3000,200,[](NRVec<double> &v, int i){v.randomize(1.);},(const double *)NULL,'n',bs);
	cout <<"Degenerate eigenvalues, blocksize "<<bs<<": "<<r;
	}
cout <<"exact: "<<dd.subvector(0,m-1);
}

//complex hermitean matrix
NRSMat<complex<double> > h(n);
h.randomize(0.05);
for(int i=0; i<n; ++i) h(i,i)= 0.5*i;
{
NRSMat<complex<double> > hh(h);
diagonalize(hh,rr,(NRMat<complex<double> > *)NULL);
}
NRVec<complex<double> > *ceivecs = new NRVec<complex<double> >[m];
block_lanczos(h,r,ceivecs,NULL,m,0,1e-8,1,3000,200,NULL,(const double *)NULL,'n',blocksize);
cout <<"Complex hermitean: eigenvalue errors "<<r-rr.subvector(0,m-1);
}

if(0) //eigensolvers when the subspace generated from the start vector is invariant (dimension m, rotated by a random orthogonal matrix if rot)
{
//method: 0 davidson, 1 block_davidson, 2 lanczos, 3 block_lanczos; with nroots<=m the lowest eigenvalues of the block are found,
//with nroots>m the methods have to continue outside the invariant subspace and find the lowest eigenvalues of the whole matrix
int n,m,nroots,method,rot;
cin>>n >>m >>nroots >>method >>rot;
NRMat<double> a(n,n);
a.randomize(1.);
for(int i=0; i<n; ++i) for(int j=0; j<=i; ++j) {if(j<m && i>=m) a(i,j)=0; a(j,i)=a(i,j);}
for(int i=0; i<n; ++i) a(i,i)= i<m? -10.+i : 2.*i;
NRMat<double> q(n,n);
q=1.;
if(rot)
	{
	NRMat<double> tmp(n,n);
	tmp.randomize(1.);
	q=tmp.transpose()*tmp;
	NRVec<double> w(n);
	diagonalize(q,w); //a random orthogonal matrix
	}
static NRVec<double> guess; //the start vector lies in the invariant subspace
guess.resize(n);
for(int i=0; i<n; ++i) guess[i]=q(i,0);
NRSMat<double> h(q*a*q.transpose());
NRVec<double> rblock(m),rall(n);
{
NRSMat<double> tmp(m);
for(int i=0; i<m; ++i) for(int j=0; j<=i; ++j) tmp(i,j)=a(i,j);
diagonalize(tmp,rblock,(NRMat<double> *)NULL);
NRSMat<double> tmp2(h);
diagonalize(tmp2,rall,(NRMat<double> *)NULL);
}
NRVec<double> r(nroots);
NRVec<double> *eivecs = new NRVec<double>[nroots];
void (*initguess)(NRVec<double> &) = [](NRVec<double> &v){v|=guess;};
switch(method)
	{
	case 0: davidson(h,r,eivecs,NULL,nroots,1,1e-6,1,1000,n+1,initguess); break;
	case 1: block_davidson(h,r,eivecs,NULL,nroots,1,1e-6,1,1000,n,initguess); break;
	case 2: lanczos(h,r,eivecs,NULL,nroots,1,1e-6,1,1000,10*n,initguess); break;
	case 3: block_lanczos(h,r,eivecs,NULL,nroots,1,1e-6,1,1000,n,initguess); break;
	}
cout <<"Eigenvalue errors "<<r-(nroots<=m?rblock:rall).subvector(0,nroots-1);
for(int i=0; i<nroots; ++i)
	{
	NRVec<double> x(n);
	h.gemv(0.,x,'n',1.,eivecs[i]);
	x.axpy(-r[i],eivecs[i]);
	cout <<"root "<<i<<" residual norm "<<x.norm()<<endl;
	}
}

if(0) //lr_block_davidson: right and left eigenvectors (two runs and pairing, or the two-sided iteration), compared with dense diagonalization
{
int n,m,blocksize;
cin>>n >>m >>blocksize;
NRMat<double> a(n,n);
a.randomize(0.03);
for(int i=0; i<n; ++i) a(i,i)= 0.5*i;
a(0,0)= -1; a(1,1)= -1; a(0,1)= 0.5; a(1,0)= -0.5; //the lowest eigenvalues are a complex pair
{
NRMat<double> tmp(a);
NRVec<double> wr(n),wi(n);
gdiagonalize(tmp,wr,wi,(NRMat<double> *)NULL,(NRMat<double> *)NULL,1,0,1);
cout <<"Exact eigenvalues (re,im)\n";
for(int i=0; i<m+2; ++i) cout <<wr[i]<<" "<<wi[i]<<endl;
}
NRVec<double> *eivecs = new NRVec<double>[m];
NRVec<double> *lefteivecs = new NRVec<double>[m];
NRVec<complex<double> > rc(m);
lr_block_davidson(a,rc,eivecs,lefteivecs,NULL,m,1,1e-8,1,1000,300,NULL,(const double *)NULL,'n',blocksize);
cout <<"Eigenvalues "<<rc;
for(int i=0; i<m; ++i)
	{
	NRVec<double> x(n),y(n);
	a.gemv(0.,x,'n',1.,eivecs[i]);
	x.axpy(-rc[i].real(),eivecs[i]);
	a.gemv(0.,y,'t',1.,lefteivecs[i]);
	y.axpy(-rc[i].real(),lefteivecs[i]);
	if(rc[i].imag()>0 && i+1<m) {x.axpy(rc[i].imag(),eivecs[i+1]); y.axpy(-rc[i].imag(),lefteivecs[i+1]);} //A u - a u + b v, A^T yu - a yu - b yv
	if(rc[i].imag()<0) {x.axpy(rc[i].imag(),eivecs[i-1]); y.axpy(-rc[i].imag(),lefteivecs[i-1]);} //A v - a v - b u, A^T yv - a yv + b yu
	cout <<"root "<<i<<" residual norms right "<<x.norm()<<" left "<<y.norm()<<" (norm of the left vector "<<lefteivecs[i].norm()<<")\n"; //not small for a pair cut by m
	}
{
double t=0;
for(int i=0; i<m; ++i) for(int j=0; j<m; ++j) t=max(t,abs(lefteivecs[i]*eivecs[j]-(i==j?1.:0.)));
cout <<"Maximum deviation from biorthonormality of the real vectors "<<t<<endl;
}
NRVec<double> r(m);
lr_block_davidson(a,r,eivecs,lefteivecs,NULL,m,0,1e-8,0,3000,8*m,NULL,(const double *)NULL,'n',blocksize);
cout <<"Real eivals (complex pairs not returned), out of core, restarts "<<r;
lr_block_davidson(a,rc,eivecs,lefteivecs,NULL,m,0,1e-8,1,1000,300,NULL,(const double *)NULL,'n',blocksize,true);
cout <<"The two-sided iteration forced "<<rc;

NRMat<complex<double> > c(n,n);
c.randomize(0.03);
for(int i=0; i<n; ++i) c(i,i)= complex<double>(0.5*i,0.3*sin(1.*i));
NRVec<complex<double> > *ceivecs = new NRVec<complex<double> >[m];
NRVec<complex<double> > *cleft = new NRVec<complex<double> >[m];
lr_block_davidson(c,rc,ceivecs,cleft,NULL,m,0,1e-8,1,1000,300,NULL,(const double *)NULL,'n',blocksize);
cout <<"Complex non-hermitean matrix "<<rc;
for(int i=0; i<m; ++i)
	{
	NRVec<complex<double> > x(n),y(n);
	c.gemv(0.,x,'n',1.,ceivecs[i]);
	x.axpy(-rc[i],ceivecs[i]);
	c.gemv(0.,y,'c',1.,cleft[i]);
	y.axpy(-conj(rc[i]),cleft[i]);
	cout <<"root "<<i<<" residual norms right "<<x.norm()<<" left "<<y.norm()<<" overlap with its right vector "<<cleft[i]*ceivecs[i]<<endl;
	}
}

if(0) //block_davidson with kramers: hermitean matrix commuting with an antiunitary K, K^2=-1, each doublet found once; compared with dense diagonalization
{
//the matrix [[A,B],[-B^*,A^*]] of dimension 2n with A hermitean and B antisymmetric commutes with K (x1,x2) = (-conj(x2),conj(x1));
//copies>1: A and B are direct sums of identical blocks rotated by a real orthogonal matrix, so that copies doublets are degenerate
int n0,copies,m,blocksize;
cin>>n0 >>copies >>m >>blocksize;
const int n=n0*copies;
auto kram=[](NRVec<complex<double> > &v) {const int n=v.size()/2; for(int i=0; i<n; ++i) {const complex<double> a=v[i], b=v[n+i]; v[i]= -conj(b); v[n+i]=conj(a);}};
NRSMat<complex<double> > h(2*n);
{
NRMat<complex<double> > a0(n0,n0),b0(n0,n0),a(n,n),b(n,n);
a0.randomize(0.05); b0.randomize(0.05);
a.clear(); b.clear();
for(int c=0; c<copies; ++c) for(int i=0; i<n0; ++i) for(int j=0; j<n0; ++j)
	{
	a(c*n0+i,c*n0+j)= i==j? complex<double>(0.5*i,0.) : 0.5*(a0(i,j)+conj(a0(j,i)));
	b(c*n0+i,c*n0+j)= 0.5*(b0(i,j)-b0(j,i));
	}
if(copies>1)
	{
	NRMat<double> o(n,n);
	o.randomize(1.);
	NRSMat<double> os(n);
	for(int i=0; i<n; ++i) for(int j=0; j<=i; ++j) os(i,j)=o(i,j)+o(j,i);
	NRVec<double> w(n);
	diagonalize(os,w,&o);
	NRMat<complex<double> > oc(n,n);
	for(int i=0; i<n; ++i) for(int j=0; j<n; ++j) oc(i,j)=o(i,j);
	a= oc*a*oc.transpose();
	b= oc*b*oc.transpose();
	}
for(int i=0; i<n; ++i) for(int j=0; j<=i; ++j) {h(i,j)=a(i,j); h(n+i,n+j)=conj(a(i,j));}
for(int i=0; i<n; ++i) for(int j=0; j<n; ++j) h(n+i,j)= -conj(b(i,j));
}
NRVec<double> exact(2*n);
{
NRSMat<complex<double> > hh(h);
diagonalize(hh,exact,(NRMat<complex<double> > *)NULL);
}
cout <<"Exact eigenvalues "<<exact.subvector(0,2*m+1);
NRVec<double> r(2*m);
NRVec<complex<double> > *x = new NRVec<complex<double> >[2*m];
for(int t=0; t<3; ++t) //in memory, with restarts, with restarts and scratch files
	{
	block_davidson(h,r,x,NULL,m,t==0,1e-8,t<2,3000,t==0?300:max(6*m,2*m+4*blocksize),NULL,(const double *)NULL,'n',blocksize,kram);
	double de=0,res=0,orth=0;
	for(int i=0; i<m; ++i)
		{
		de=max(de,abs(r[i]-exact[2*i]));
		NRVec<complex<double> > y= h*x[i];
		y.axpy(-r[i],x[i]);
		res=max(res,y.norm());
		NRVec<complex<double> > kx=x[i];
		kx.copyonwrite();
		kram(kx);
		for(int j=0; j<m; ++j) orth=max(orth,max(abs(x[j]*x[i]-(i==j?1.:0.)),abs(kx*x[j])));
		}
	cout <<(t==0?"In memory":t==1?"Restarts":"Restarts, out of core")<<": maximum eigenvalue error "<<de<<" residual "<<res<<" deviation from orthonormality (with the partners) "<<orth<<endl;
	}
block_davidson(h,r,x,NULL,2*m,0,1e-8,1,3000,300,NULL,(const double *)NULL,'n',blocksize); //verbose shows twice as many products
cout <<"Without kramers, both vectors of each doublet: eigenvalue errors "<<r-exact.subvector(0,2*m-1);
{
const double target=exact[2*n/3]+0.01;
block_davidson(h,r,x,NULL,m,0,1e-8,1,3000,min(2*n,400),NULL,&target,'n',blocksize,kram);
cout <<"Target "<<target<<": eigenvalues "<<r.subvector(0,m-1);
}
//real matrix: the complex hermitean matrix X+iY as [[X,-Y],[Y,X]], K = multiplication by i, (u,v) -> (-v,u)
{
NRSMat<complex<double> > c(n0);
c.randomize(0.05);
for(int i=0; i<n0; ++i) c(i,i)=0.5*i;
NRSMat<double> a(2*n0);
for(int i=0; i<n0; ++i) for(int j=0; j<=i; ++j) {a(i,j)=c(i,j).real(); a(n0+i,n0+j)=c(i,j).real();}
for(int i=0; i<n0; ++i) for(int j=0; j<n0; ++j) a(n0+i,j)= j<=i? c(i,j).imag() : -c(j,i).imag();
NRVec<double> ex(n0),rr(m);
diagonalize(c,ex,(NRMat<complex<double> > *)NULL);
NRVec<double> *xr = new NRVec<double>[m];
block_davidson(a,rr,xr,NULL,m,0,1e-8,1,1000,300,NULL,(const double *)NULL,'n',blocksize,
	[](NRVec<double> &v) {const int n=v.size()/2; for(int i=0; i<n; ++i) {const double a=v[i]; v[i]= -v[n+i]; v[n+i]=a;}});
cout <<"Real matrix with K = i: eigenvalue errors "<<rr-ex.subvector(0,m-1);
}
//an operator with K^2=+1 is refused
try {block_davidson(h,r,x,NULL,m,0,1e-8,1,1000,300,NULL,(const double *)NULL,'n',blocksize,[](NRVec<complex<double> > &v) {v.conjugateme();}); cout <<"ERROR: K^2=+1 accepted\n";}
catch(LAerror &e) {cout <<"K^2=+1 refused\n";}
}

if(0)
{
NRMat<double> a;
NRVec<double> b;
cin >>a>>b;
NRMat<double> aa(a);
NRVec<double> x = svd_solve(aa,b);
cout <<x;
cout <<"Error = "<< (a*x-b).norm()<<endl;
}

if(0)
{
NRMat<double> a;
NRMat<double> b;
cin >>a>>b;
NRMat<double> aa(a);
NRMat<double> x = svd_solve(aa,b);
cout <<x;
cout <<"Error = "<< (a*x-b).norm()<<endl;
}

if(0)
{
int n;
cin>>n;
NRMat<double> a(n,n);
a.randomize(.5);
NRMat<double>  ae = exp(a);
NRMat<double> aa = log(ae);
cout <<a;
cout <<aa;
cout <<"Error = "<<(a-aa).norm()<<endl;
}


if(0)
{
int n;
cin>>n;
NRMat<double> a(n,n);
a.randomize(.5);
NRMat<double>  ax = a.transpose()*a;
NRMat<double> al = log(ax);
NRMat<double> aa = exp(al);
cout <<ax;
cout <<aa;
cout <<"Error = "<<(ax-aa).norm()<<endl;
}

if(0)
{
int n=3;
NRVec<INDEXGROUP> s(4);
for(int i=0; i<4; ++i) 
	{
	s[i].number=1;
	s[i].symmetry=0;
	s[i].offset=0;
	s[i].range=n;
	}
Tensor<double> t(s);
t.randomize(1.);
INDEXNAME list[4]={"i","j","k","l"}; 
t.names=list;
cout <<t;
Tensor<double> t1 = t.subtensor1(2);
cout <<t1;
}

if(0)
{
int n=2;
NRVec<INDEXGROUP> s(4);
for(int i=0; i<4; ++i) 
	{
	s[i].number=1;
	s[i].symmetry=0;
	s[i].offset=0;
	s[i].range=n+i;
	}
Tensor<double> t(s);
t.randomize(1.);
t.numpy_write("test.npy","<f8");

Tensor<double> tt;
tt.numpy_read("test.npy");
cout<<t;
cout<<tt;
cout <<"Error = "<<(t-tt).norm()<<endl;
}

if(0)
{
Tensor<double> tt;
tt.numpy_read(argv[1]);
//cout<<tt;
cout<<"part\n"<<tt.subtensor1(0);
cout<<"part\n"<<tt.subtensor1(1);
cout<<"part\n"<<tt.subtensor1(2);
}

if(0)
{
int n;
cin >>n;
NRPerm<int> p(n); p.randomize();
NRPerm<int> q=p.inverse();
p.inverseme();
if(p!=q) laerror("inverseme failed");
else cout <<p<<"OK\n";
}

if(0)
{
int n;
cin >>n;
NRMat<double> a(n,n);
a.randomize(1.);
NRMat<double> b=a.inverse();
NRMat<double> c=a.svdinverse(1e-14);
cout<< "inverses diff = "<<(b-c).norm()<<endl;
cout<< "inverse error = "<<(a*b).norm(1.)<<endl;
cout<< "svdinverse error = "<<(a*c).norm(1.)<<endl;

NRMat<double> aa(a);
double det=determinant_destroy(aa);

NRMat<double> adj=a.absadjoint();
cout <<"det = "<<det<<endl;
cout <<"adjoint error = "<<(a*adj).norm(abs(det))<<endl;

}

if(0) //determinants: LAPACK decomposition without right-hand sides against the inline elimination, general and packed storage, singular matrix
{
int n;
cin>>n;
NRMat<double> a(n,n);
a.randomize(1.);
NRMat<double> b(a),b2(a);
const double d=lapack_determinant_destroy(b);
cout <<"det = "<<d<<" relative difference of small_determinant_destroy = "<<(small_determinant_destroy(b2)-d)/d<<" of determinant = "<<(determinant(a)-d)/d<<endl;
NRMat<complex<double> > c(n,n);
c.randomize(1.);
NRMat<complex<double> > cc(c),cc2(c);
const complex<double> dc=lapack_determinant_destroy(cc);
cout <<"complex det = "<<dc<<" relative difference of small_determinant_destroy = "<<abs(small_determinant_destroy(cc2)-dc)/abs(dc)<<" of determinant = "<<abs(determinant(c)-dc)/abs(dc)<<endl;
NRMat<double> h=a+a.transpose();
NRSMat<double> hs(h);
cout <<"relative difference of the determinants in packed and general storage = "<<(determinant(hs)-determinant(h))/determinant(h)<<endl;
a.copyonwrite();
for(int j=0; j<n; ++j) a(n-1,j)=0;
b=a;
b2=a;
cout <<"determinants of a singular matrix (no error should be raised) = "<<lapack_determinant_destroy(b)<<" "<<small_determinant_destroy(b2)<<endl;
}

if(0) //pivot_transform: applied twice it returns the original matrix; inverse and Schur complement blocks; determinant of the pivot block
{
int n,m,k;
cin>>n>>m>>k;
NRMat<double> a(n,m);
a.randomize(1.);
NRPerm<int> pr(n),pc(m);
pr.randomize();
pc.randomize();
NRVec<int> rows(k),cols(k),orows(n-k),ocols(m-k);
for(int i=0; i<k; ++i) {rows[i]=pr[i+1]-1; cols[i]=pc[i+1]-1;}
for(int i=k; i<n; ++i) orows[i-k]=pr[i+1]-1;
for(int i=k; i<m; ++i) ocols[i-k]=pc[i+1]-1;
double det;
NRMat<double> r=pivot_transform(a,rows,cols,&det);
cout <<"Error of the double transform = "<<(pivot_transform(r,rows,cols)-a).norm()<<endl;
NRMat<double> b=a.submatrix(rows,cols);
cout <<"Error of the determinant = "<<det-determinant(b)<<endl;
NRMat<double> one(k,k); one=1.;
cout <<"Error of the inverse block = "<<(b*r.submatrix(rows,cols)-one).norm()<<endl;
if(n>k&&m>k) cout <<"Error of the Schur complement = "<<(r.submatrix(orows,ocols)-a.submatrix(orows,ocols)+a.submatrix(orows,cols)*calcinverse(b)*a.submatrix(rows,ocols)).norm()<<endl;
}

if(0) //transposed binary put/get of a matrix: the file is the plain storage of the transposed matrix
{
int n,m;
cin>>n>>m;
NRMat<double> a(n,m),b,c;
a.randomize(1.);
NRMat<int> ia(n,m),ib,ic;
for(int i=0; i<n; ++i) for(int j=0; j<m; ++j) ia(i,j)=1000*i+j;
int f=open("transposed_put_get.tmp",O_RDWR|O_CREAT|O_TRUNC,0600);
a.put(f,true,true);
ia.put(f,true,true);
lseek(f,0,SEEK_SET);
b.get(f,true,true);
ib.get(f,true,true);
lseek(f,0,SEEK_SET);
c.get(f,true,false);
ic.get(f,true,false);
close(f);
unlink("transposed_put_get.tmp");
cout <<"Error of get after put, both transposed = "<<(b-a).norm()<<" "<<(ib!=ia)<<endl;
int err=0;
for(int i=0; i<n; ++i) for(int j=0; j<m; ++j) if(c(j,i)!=a(i,j) || ic(j,i)!=ia(i,j)) ++err;
cout <<"Dimensions of the plain read "<<c.nrows()<<" "<<c.ncols()<<", number of elements differing from the transposed matrix = "<<err<<endl;
}

if(0) //hash() and checksum(): exact and numerical comparison of the contents
{
int n,m;
cin>>n>>m;
NRMat<double> a(n,m),b;
a.randomize(1.);
b=a;
cout <<"hashes of equal matrices "<<a.hash()<<" "<<b.hash()<<" checksums "<<a.checksum()<<" "<<b.checksum()<<endl;
b.copyonwrite();
b(n/2,m/2)+=1e-10;
cout <<"after a change of one element by 1e-10: hash "<<b.hash()<<" difference of the checksums "<<b.checksum()-a.checksum()<<" for another seed "<<b.checksum(1)-a.checksum(1)<<endl;
NRMat<double> c(n,m);
c.randomize(1.);
cout <<"error of the linearity of the checksum = "<<(a*2.5+c).checksum()-(2.5*a.checksum()+c.checksum())<<endl;
NRVec<complex<double> > z(n*m);
z.randomize(1.);
const complex<double> phase=std::polar(1.,0.7);
cout <<"complex checksum "<<z.checksum()<<" error after a multiplication by a phase = "<<abs((z*phase).checksum()-phase*z.checksum())<<endl;
NRVec<NRVec<NRMat<double> > > nested(2);
nested[0].resize(2);
nested[1].resize(1);
nested[0][0]=a;
nested[0][1]=c;
nested[1][0]=a;
cout <<"nested object: hash "<<nested.hash()<<" checksum "<<nested.checksum()<<endl;
NRSMat<double> s(n);
s.randomize(1.);
NRVec<int> iv(n);
for(int i=0; i<n; ++i) iv[i]=i;
cout <<"symmetric matrix: hash "<<s.hash()<<" checksum "<<s.checksum()<<"; hash of an integer vector chained with it "<<iv.hash(s.hash())<<endl;
//tensor: the shape enters, the names only on request
INDEXGROUP g;
g.number=3;
g.symmetry= -1;
#ifndef LA_TENSOR_ZERO_OFFSET
g.offset=0;
#endif
g.range=n;
Tensor<double> t(g);
t.randomize(1.);
Tensor<double> t2(t);
g.symmetry=1;
Tensor<double> t3(g);
t3.data=t.data;
cout <<"tensors: equal "<<(t.hash()==t2.hash())<<", other symmetry of the same data "<<(t.hash()==t3.hash())<<", difference of their checksums "<<t.checksum()-t3.checksum()<<endl;
t2.defaultnames();
cout <<"named tensor: hash without names equal "<<(t.hash()==t2.hash())<<", with names "<<(t.hash(LA_HASH_INIT,true)==t2.hash(LA_HASH_INIT,true))<<endl;
//equality of tensors: shape, data and names; tensors as keys of a hash table
Tensor<double> t4(t), t5(t2);
cout <<"tensor equal to its copy "<<(t==t4)<<", to the named copy "<<(t==t2)<<", named copies equal "<<(t2==t5)<<", other shape "<<(t==t3)<<endl;
t5.defaultnames("j");
t4.data.copyonwrite();
t4.data[0]+=1e-14;
cout <<"other names "<<(t2==t5)<<", data changed by 1e-14 "<<(t==t4)<<endl;
std::unordered_map<Tensor<double>,int> ttable;
ttable[t]=1;
ttable[t2]=2;
ttable[t4]=3;
cout <<"hash table with tensors as keys: size "<<ttable.size()<<", values "<<ttable[t]<<" "<<ttable[t2]<<" "<<ttable[t4]<<endl;
//fourindex_dense has both from the matrix it is derived from
fourindex_dense<twoelectronrealmullikan,double,int> f(n);
f.randomize(1.);
cout <<"fourindex_dense: hash "<<f.hash()<<" checksum "<<f.checksum()<<endl;
//vectors as keys of a hash table
std::unordered_map<NRVec<int>,int> table;
for(int i=0; i<5; ++i)
	{
	NRVec<int> key(3);
	key[0]=i;
	key[1]=i*i;
	key[2]= -i;
	table[key]=10*i;
	}
NRVec<int> key(3);
key[0]=3;
key[1]=9;
key[2]= -3;
cout <<"hash table with vectors as keys: size "<<table.size()<<", value found for the key (3,9,-3) = "<<table[key]<<", number of entries with another key "<<table.count(iv)<<endl;
//for a derived class the hash function has to be given
std::unordered_map<NRPerm<int>,int,LA::Hash> ptable;
NRPerm<int> perm(4);
perm.identity();
for(int i=0; i<24; ++i)
	{
	ptable[perm]=i;
	perm.next();
	}
perm.identity();
cout <<"hash table with permutations as keys: size "<<ptable.size()<<", value found for the identity = "<<ptable[perm]<<endl;
}

if(0) //xgemm: multiplication restricted to the leading rows of a matrix against NRMat::gemm
{
int n;
cin >>n;
typedef complex<double> C;
NRMat<C> a(2*n,n+1),b(n+1,n+2),c(2*n,n+2),d(n,n+2);
a.randomize(1.); b.randomize(1.); c.randomize(1.);
for(int i=0; i<n; ++i) for(int j=0; j<n+2; ++j) d(i,j)=c(i,j);
NRMat<C> a1(n,n+1);
for(int i=0; i<n; ++i) for(int j=0; j<n+1; ++j) a1(i,j)=a(i,j);
const C alpha(0.5,2.), beta(-1.,0.25);
d.gemm(beta,a1,'n',b,'n',alpha);
NRMat<C> c0(c);
c.copyonwrite();
xgemm('n','n',n,n+2,n+1,alpha,(const C *)a[0],n+1,(const C *)b[0],n+2,beta,c[0],n+2); //the leading n rows only
double err=0,rest=0;
for(int i=0; i<2*n; ++i) for(int j=0; j<n+2; ++j) {if(i<n) err+=abs(c(i,j)-d(i,j)); else rest+=abs(c(i,j)-c0(i,j));}
cout <<"xgemm on the leading rows: error "<<err<<" change of the other rows "<<rest<<endl;
NRMat<double> ar(n,n+1),br(n+3,n+1),cr(n,n+3),dr(n,n+3);
ar.randomize(1.); br.randomize(1.); cr.randomize(1.); dr=cr; dr.copyonwrite(); cr.copyonwrite();
dr.gemm(0.5,ar,'n',br,'t',2.);
xgemm('n','t',n,n+3,n+1,2.,(const double *)ar[0],n+1,(const double *)br[0],n+1,0.5,cr[0],n+3);
cout <<"real xgemm with a transposed factor: error "<<(cr-dr).norm()<<endl;
}

if(0) //fourindex symmetry twoelectroncomplexmullikanAB, (ij|kl)=(ji|lk)^*: qiterator and piterator (with scaling) against a dense array
{
int n;
cin >>n;
typedef complex<double> C;
fourindex_dense<nosymmetry,C,int> v(n);
fourindex<int,C> f(n,twoelectroncomplexmullikanAB);
int nstored=0;
for(int i=1; i<=n; ++i) for(int j=1; j<=i; ++j) for(int k=1; k<=n; ++k) for(int l=1; l<=n; ++l)
	{
	if(i==j && k<l) continue; //(ii|kl) = (ii|lk)^*
	C x(RANDDOUBLESIGNED(),RANDDOUBLESIGNED());
	if(i==j && k==l) x.imag(0.); //real by the symmetry
	v(i,j,k,l)=x;
	v(j,i,l,k)=conj(x);
	f.add(i,j,k,l,x);
	++nstored;
	}
fourindex_dense<nosymmetry,C,int> w(n);
w.clear();
int nq=0;
fourindex<int,C>::qiterator q;
for(q=f.qbegin(); q.notend(); ++q) {w(q->index.indiv.i,q->index.indiv.j,q->index.indiv.k,q->index.indiv.l) += q->elem; ++nq;}
cout <<"stored "<<nstored<<" generated by qiterator "<<nq<<" of "<<n*n*n*n<<" error "<<(w-v).norm()<<endl;
w.clear();
int np=0;
fourindex<int,C>::piterator p;
for(p=f.pbegin(); p.notend(); ++p) {w(p->index.indiv.i,p->index.indiv.j,p->index.indiv.k,p->index.indiv.l) += p->elem; ++np;}
cout <<"generated by piterator "<<np<<" error of the sum with scaling "<<(w-v).norm()<<endl;
}

if(0) //exp() of an antihermitean matrix with the option antihermitean: unitary to rounding accuracy by Newton-Schulz steps
{
int n;
double scale;
cin >>n >>scale; //dimension and size of the elements, e.g. 100 0.3 or 100 9
NRMat<double> k(n,n);
k.randomize(scale);
k=k-k.transpose();
NRMat<complex<double> > c(n,n);
c.randomize(scale);
c=c-c.transpose(true);
{
NRMat<double> u0=exp(k), u=exp(k,false,-1,-1,true), d0=u0.transpose()*u0, d=u.transpose()*u;
d0-=1.; d-=1.;
cout <<"real: |u^T u - 1| "<<d0.norm()<<" -> "<<d.norm()<<", change of u "<<(u-u0).norm()<<endl;
NRMat<complex<double> > v0=exp(c), v=exp(c,false,-1,-1,true), e0=v0.transpose(true)*v0, e=v.transpose(true)*v;
e0-=1.; e-=1.;
cout <<"complex: |u^+ u - 1| "<<e0.norm()<<" -> "<<e.norm()<<", change of u "<<(v-v0).norm()<<endl;
//a series truncated to 4 terms: the result is still unitary, with the error of the truncated series
u0=exp(k,false,-1,4); u=exp(k,false,-1,4,true); d0=u0.transpose()*u0; d=u.transpose()*u;
d0-=1.; d-=1.;
cout <<"4 terms of the series: |u^T u - 1| "<<d0.norm()<<" -> "<<d.norm()<<", error of the exponential "<<(u0-exp(k)).norm()<<" -> "<<(u-exp(k)).norm()<<endl;
}
//sparse types (the conjugated transpose of SparseMat) against the dense result; small norm and 4 terms of the series, so that
//the correction is really done and the sparse threshold applied to the scaled coefficients of a large matrix does not interfere
{
NRMat<double> ks(k);
ks.copyonwrite();
for(int i=0; i<n; ++i) for(int j=0; j<n; ++j) if((i+2*j)%5 && (j+2*i)%5) ks(i,j)=0;
ks*=0.5/ks.norm();
NRMat<double> u=exp(ks,true,-1,4,true);
SparseMat<double> s(ks);
CSRMat<double> cs(ks);
NRMat<double> us0(exp(s,true,-1,4)), us(exp(s,true,-1,4,true)), uc(exp(cs,true,-1,4,true)), d0=us0.transpose()*us0, d=us.transpose()*us, dc=uc.transpose()*uc;
d0-=1.; d-=1.; dc-=1.;
cout <<"SparseMat: |u^T u - 1| "<<d0.norm()<<" -> "<<d.norm()<<", CSRMat "<<dc.norm()<<"; differences from the dense result "<<(us-u).norm()<<" "<<(uc-u).norm()<<endl;
SparseMat<complex<double> > sc(c);
cout <<"SparseMat<complex>::transpose(true) error "<<(NRMat<complex<double> >(sc.transpose(true))-c.transpose(true)).norm()<<endl;
}
//a matrix which is not antihermitean gives a result far from unitary and is refused
k.randomize(1.);
try {NRMat<double> u=exp(k,false,-1,-1,true); cout <<"ERROR: a general matrix was accepted\n";}
catch(LAerror &e) {cout <<"general matrix refused\n";}
}

if(0) //generalized diagonalize with singularity_thr: singular metric of a given rank, against the regular problem in an orthonormal basis of its range
{
int n,rank;
double thr;
cin >>n >>rank >>thr; //e.g. 12 7 1e-10
typedef complex<double> C;
NRMat<C> y(n,rank);
y.randomize(1.);
NRMat<C> b=y*y.transpose(true);
NRMat<C> a(n,n);
a.randomize(1.);
a=a+a.transpose(true);
//reference
NRMat<C> q(b);
NRVec<double> s(n);
diagonalize(q,s);
q=q.submatrix(0,n-1,n-rank,n-1);
NRMat<C> ar=q.transpose(true)*(a*q), br=q.transpose(true)*(b*q);
NRVec<double> wr(rank);
cout <<"LAPACK path returns "<<diagonalize(ar,wr,true,true,0,&br)<<endl;
//dense and packed storage, eigenvectors in columns and in rows
for(int corder=1; corder>=0; --corder)
	{
	NRMat<C> c(a),bb(b),v(n,n);
	NRSMat<C> as(a),bs(b);
	NRVec<double> w(n),ws(n);
	int nkept=diagonalize(c,w,true,corder,0,&bb,1,thr);
	int nkepts=diagonalize(as,ws,&v,corder,0,&bs,1,thr);
	if(!corder) {c=c.transpose(true); v=v.transpose(true);}
	double err=0;
	for(int i=0; i<rank && i<nkept; ++i) err+=abs(w[i]-wr[i]);
	NRMat<C> sc=c.transpose(true)*(b*c), hc=c.transpose(true)*(a*c);
	for(int i=0; i<nkept; ++i) {sc(i,i)-=1.; hc(i,i)-=w[i];}
	cout <<"corder "<<corder<<": kept "<<nkept<<" "<<nkepts<<" of "<<n<<", eigenvalue error "<<err<<", |c^+ b c - 1| "<<sc.norm()<<", |c^+ a c - w| "<<hc.norm()
		<<", packed: eigenvalue difference "<<(ws-w).norm()<<", b unchanged "<<(bb-b).norm()<<endl;
	}
}

if(0) //fourindex_dense with a stored number of orbitals (nosymmetry, antisymtwoelectronrealdiracAB, antisymtwoelectronrealdirac): get with dimensions into an empty object sets nbas()
{
int n;
cin >>n; //at least 2: the antisymmetric type is empty for 0 and 1 orbital, which cannot be distinguished
fourindex_dense<nosymmetry,double,int> a(n),a1;
fourindex_dense<antisymtwoelectronrealdiracAB,double,int> b(n),b1;
fourindex_dense<antisymtwoelectronrealdirac,double,int> c(n),c1;
a.randomize(1.);
b.randomize(1.);
c.randomize(1.);
int f=open("fourindex_get_test",O_CREAT|O_TRUNC|O_RDWR,0666);
a.put(f,true);
b.put(f,true);
c.put(f,true);
NRSMat<double> wrong(n*n+1);
wrong.put(f,true);
lseek(f,0,SEEK_SET);
a1.get(f,true);
b1.get(f,true);
c1.get(f,true);
cout <<"nbas after get: "<<a1.nbas()<<" "<<b1.nbas()<<" "<<c1.nbas()<<" (should be "<<n<<")\n";
double err=0;
for(int i=1; i<=n; ++i) for(int j=1; j<=n; ++j) for(int k=1; k<=n; ++k) for(int l=1; l<=n; ++l)
	err+=abs(a1(i,j,k,l)-a(i,j,k,l))+abs(b1(i,j,k,l)-b(i,j,k,l))+abs(c1(i,j,k,l)-c(i,j,k,l));
cout <<"error of the elements read "<<err<<endl;
try {b1.get(f,true); cout <<"ERROR: a matrix of a wrong dimension accepted\n";}
catch(LAerror &e) {cout <<"matrix of a wrong dimension refused\n";}
close(f);
unlink("fourindex_get_test");
}

if(0) //trustregion_eigenstep called directly: optimality conditions of the subproblem min g.p + p.B.p/2, |p| <= delta, for an indefinite B
{
int n;
double delta;
cin >>n >>delta; //e.g. 20 0.5; a large delta with a positive definite B gives the Newton step
for(int definite=0; definite<2; ++definite)
	{
	NRSMat<double> B(n);
	B.randomize(1.);
	if(definite) {NRMat<double> b(B); B=NRSMat<double>(b*b); for(int i=0; i<n; ++i) B(i,i)+=0.1;}
	NRVec<double> g(n);
	g.randomize(1.);
	NRVec<double> p=trustregion_eigenstep(g,B,delta);
	NRSMat<double> Bc(B);
	NRVec<double> lam(n);
	diagonalize(Bc,lam,(NRMat<double> *)NULL);
	NRVec<double> r=B*p+g; //must be -mu p with mu >= max(0,-lambda_min), and mu=0 inside the region
	double mu= -(r*p)/(p*p);
	r.axpy(mu,p);
	double q=g*p+0.5*(p*(B*p));
	//the model must not be lower at random points of the ball
	int nlower=0;
	for(int k=0; k<1000; ++k)
		{
		NRVec<double> x(n);
		x.randomize(1.);
		x*= delta*pow(RANDDOUBLE(),1./n)/x.norm();
		if(g*x+0.5*(x*(B*x)) < q-1e-12) ++nlower;
		}
	cout <<(definite?"positive definite":"indefinite")<<" B, lowest eigenvalue "<<lam[0]<<": |p| = "<<p.norm()<<" (delta "<<delta<<"), mu = "<<mu
		<<" (must be >= "<<max(0.,-lam[0])<<"), |(B+mu)p+g| = "<<r.norm()<<", model value "<<q<<", random points below it: "<<nlower<<endl;
	}
//hard case: g orthogonal to the lowest eigenvector
{
NRSMat<double> B(n);
B.clear();
for(int i=0; i<n; ++i) B(i,i)= i-1.; //lowest eigenvalue -1 along e_0
NRVec<double> g(n);
g.randomize(1e-3);
g[0]=0;
NRVec<double> p=trustregion_eigenstep(g,B,delta);
cout <<"hard case: |p| = "<<p.norm()<<" (delta "<<delta<<"), component along the lowest eigenvector "<<p[0]<<", |(B+1)p+g| = "<<(B*p+p+g).norm()<<endl;
}
}

if(0) //trustregion_lowrankstep (Hessian diag(d) + U S U^T, Woodbury formula) against trustregion_eigenstep on the dense matrix
{
int m,r;
double delta;
cin >>m >>r >>delta; //e.g. 60 6 1.5
for(int c=0; c<5; ++c)
	{
	NRVec<double> g(m),d(m);
	g.randomize(1.);
	d.randomize(1.);
	NRMat<double> U(m,r);
	U.randomize(1.);
	NRSMat<double> S(r);
	S.randomize(1.);
	const char *names[]={"positive diagonal, indefinite S","indefinite diagonal, positive semidefinite S","negative semidefinite S","singular S","hard case"};
	if(c==0) for(int i=0; i<m; ++i) d[i]=1+abs(d[i]);
	if(c==1 || c==2) {NRMat<double> s(S); S=NRSMat<double>(s*s); if(c==2) S*= -1.;}
	if(c==3) for(int i=r/2; i<r; ++i) for(int j=0; j<=i; ++j) S(i,j)=0;
	if(c==4) {for(int i=0; i<m; ++i) d[i]=1+i; d[m/2]= -2; g*=1e-2; g[m/2]=0; for(int k=0; k<r; ++k) U(m/2,k)=0; S*=0.01;} //g orthogonal to the lowest eigenvector e_{m/2}
	NRMat<double> Bfull=U*NRMat<double>(S)*U.transpose();
	for(int i=0; i<m; ++i) Bfull(i,i)+=d[i];
	NRSMat<double> B(Bfull);
	NRVec<double> p0=trustregion_eigenstep(g,B,delta), p=trustregion_lowrankstep(g,d,U,S,delta);
	//in the hard case the two solvers may complete the step along the lowest eigenvector with opposite signs: the model values are then equal
	cout <<names[c]<<": |p| = "<<p.norm()<<" (delta "<<delta<<"), difference from the dense solver "<<(p-p0).norm()
		<<", model values "<<g*p+0.5*(p*(B*p))<<" "<<g*p0+0.5*(p0*(B*p0))<<endl;
	}
//no low-rank part
{
NRVec<double> g(m),d(m);
g.randomize(1.);
d.randomize(1.);
NRMat<double> U(m,0);
NRSMat<double> S(0);
NRSMat<double> B(m);
B.clear();
for(int i=0; i<m; ++i) B(i,i)=d[i];
cout <<"diagonal only: difference from the dense solver "<<(trustregion_lowrankstep(g,d,U,S,delta)-trustregion_eigenstep(g,B,delta)).norm()<<endl;
}
}

if(0) //joint_diagonalize: commuting matrices (exactly diagonalizable together), general matrices (stationarity), a single matrix against diagonalize
{
int n,nmat;
double tol;
cin >>n >>nmat >>tol; //e.g. 12 3 0
NRMat<double> r(n,n);
r.randomize(1.);
NRSMat<double> s(r*r.transpose());
NRVec<double> w(n);
NRMat<double> q(n,n);
diagonalize(s,w,&q);
NRVec<NRSMat<double> > a(nmat),a0(nmat);
for(int k=0; k<nmat; ++k)
	{
	NRVec<double> d(n);
	d.randomize(1.);
	NRMat<double> qd=q;
	qd.diagmultr(d);
	a[k]=NRSMat<double>(qd*q.transpose());
	a0[k]=a[k]; a0[k].copyonwrite();
	}
auto offdiag=[](const NRVec<NRSMat<double> > &x) {double f=0; for(int k=0; k<x.size(); ++k) for(int i=0; i<x[k].nrows(); ++i) for(int j=0; j<i; ++j) f+=x[k](i,j)*x[k](i,j); return sqrt(f);};
NRMat<double> u(n,n);
u=1.;
int sweeps=joint_diagonalize(a,&u,tol);
double err=0;
for(int k=0; k<nmat; ++k) err+=(NRMat<double>(a[k])-u.transpose()*NRMat<double>(a0[k])*u).norm();
cout <<"commuting matrices: sweeps "<<sweeps<<", norm of the off-diagonal elements "<<offdiag(a)<<", |a - U^T a0 U| = "<<err<<", |U^T U - 1| = "<<(u.transpose()*u-1.).norm()<<endl;
for(int k=0; k<nmat; ++k) {NRMat<double> x(n,n); x.randomize(1.); a[k]=NRSMat<double>(x+x.transpose());}
sweeps=joint_diagonalize(a,(NRMat<double> *)NULL,tol,100000);
double g=0;
for(int i=1; i<n; ++i) for(int j=0; j<i; ++j) {double x=0; for(int k=0; k<nmat; ++k) x+=a[k](i,j)*(a[k](i,i)-a[k](j,j)); if(abs(x)>g) g=abs(x);}
cout <<"general matrices: sweeps "<<sweeps<<", largest element of the gradient sum_k a_ij (a_ii - a_jj) = "<<g<<endl;
NRVec<NRSMat<double> > b(1);
{NRMat<double> x(n,n); x.randomize(1.); b[0]=NRSMat<double>(x+x.transpose());}
NRSMat<double> bcopy=b[0]; bcopy.copyonwrite();
diagonalize(bcopy,w,&q);
joint_diagonalize(b,(NRMat<double> *)NULL,tol);
NRVec<double> e(n);
for(int i=0; i<n; ++i) e[i]=b[0](i,i);
e.sort();
cout <<"single matrix: |eigenvalues - those of diagonalize| = "<<(e-w).norm()<<endl;
}

if(0) //testbed of the general methods
{
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);

int n;
cin >>n;
NRVec<double> x(n);
x.randomize(1.);
testproblem<double> problem;
//BFGS_hyperparameters<double> param; //tested
//LBFGS_hyperparameters<double> param; //tested
//CG_hyperparameters<double> param; //tested
//NelderMead_hyperparameters<double> param; //tested
//Powell_hyperparameters<double> param; //tested
//SGD_hyperparameters<double> param; //tested
//Adam_hyperparameters<double> param; //tested
//SPSA_hyperparameters<double> param; //tested
GDIIS_hyperparameters<double> param;
param.my_maxstep=100;
param.my_f_thr=1e-6;
param.my_x_thr=1e-3;
param.my_g_thr=1e-3; //gradient methods
//param.my_lr=1e-2; //first-order methods
param.my_maxstep=2000; //first-order methods
//param.my_update=QN_BFGS; //tested
//param.my_update=QN_DFP; //tested
//param.my_update=QN_SR1; //tested
cout << "initial " <<x<<endl;
//BFGS_Optimizer<double> o; //tested
//LBFGS_Optimizer<double> o; //tested
//CG_Optimizer<double> o; //tested
//NelderMead_Optimizer<double> o; //tested
//Powell_Optimizer<double> o; //tested
//SGD_Optimizer<double> o; //tested
//Adam_Optimizer<double> o; //tested
//SPSA_Optimizer<double> o; //tested
GDIIS_Optimizer<double> o;
gradient_hyperparameters<double> achieved; //gradient methods
//hyperparameters<double> achieved; //derivative-free methods
optresult<double> res=o.minimize(&problem,x,&param,&achieved);
cout << "optimized " <<x<<endl;
cout << "converged "<<res.converged<<" f= "<<res.f<<" iterations "<<achieved.my_maxstep<<" function evaluations "<<achieved.my_maxfunc<<" last df "<<achieved.my_f_thr<<" last dx "<<achieved.my_x_thr<<" |g| "<<achieved.my_g_thr<<endl; //gradient methods
//cout << "converged "<<res.converged<<" f= "<<res.f<<" iterations "<<achieved.my_maxstep<<" function evaluations "<<achieved.my_maxfunc<<" last df "<<achieved.my_f_thr<<" last dx "<<achieved.my_x_thr<<endl; //derivative-free methods
double r=problem.funcgrad(x,NULL);
cout <<r<<endl;
}

if(1) //testbed of the optimization with frozen parameters
{
const int n=10;
NRVec<double> x(n);
x.randomize(1.);
testproblem<double> problem;
bitvector frozen(n);
for(int i=0; i<n; i+=3) frozen.set(i); //every third parameter frozen
FrozenOptProblem<double> fproblem(&problem,x,frozen);
NRVec<double> xr=fproblem.reduce(x);
BFGS_hyperparameters<double> param;
param.my_g_thr=1e-6;
cout << "initial " <<x<<endl;
BFGS_Optimizer<double> o;
optresult<double> res=o.minimize(&fproblem,xr,&param);
NRVec<double> xopt=fproblem.expand(xr);
cout << "optimized " <<xopt<<endl;
cout << "converged "<<res.converged<<" f= "<<res.f<<endl;
const NRVec<double> &xc=x; //x is shared with fproblem.xfull, read-only access
for(int i=0; i<n; ++i) if(frozen[i] && xopt[i]!=xc[i]) cout <<"ERROR: frozen parameter "<<i<<" changed\n";
}

if(1) //testbed of the search for saddle points: P-RFO on the Mueller-Brown potential
{
testproblem_mullerbrown<double> problem;
NRVec<double> x(2);
x[0]= -0.7; x[1]=0.6; //near the saddle point (-0.822,0.624)
PRFO_hyperparameters<double> param;
param.my_saddle_order=1;
param.my_g_thr=1e-8;
//param.my_hessian_recompute=1000; //exact Hessian only at the start, then Bofill updates
cout << "initial " <<x<<endl;
PRFO_Optimizer<double> o;
hyperparameters<double> achieved;
optresult<double> res=o.minimize(&problem,x,&param,&achieved);
cout << "stationary point " <<x<<endl;
cout << "converged "<<res.converged<<" V= "<<res.f<<" function evaluations "<<achieved.my_maxfunc<<" Hessian index "<<achieved.my_saddle_order<<endl;
}

if(1) //testbed of the least-squares fitting: Levenberg-Marquardt on the NIST problem Misra1a
{
testproblem_misra1a<double> problem;
NRVec<double> b(2);
for(int i=0; i<2; ++i) b[i]=problem.start(0,i);
LM_hyperparameters<double> param;
param.my_g_thr=1e-9;
//param.my_scaling=true; //Marquardt scaling
cout << "initial " <<b<<endl;
LM_Optimizer<double> o;
hyperparameters<double> achieved;
optresult<double> res=o.minimize(&problem,b,&param,&achieved);
cout << "fitted parameters " <<b<<endl;
cout << "certified         "<<problem.certified(0)<<" "<<problem.certified(1)<<endl;
cout << "converged "<<res.converged<<" residual sum of squares "<<2*res.f<<" certified "<<problem.rss()<<" function evaluations "<<achieved.my_maxfunc<<endl;
}

if(0) //fourindex_dense rdm2AA and rdm2AB: hermitian in the pair exchange for complex scalars, the real-named base types stay symmetric; sparse iterator with the new symmetry
{
int n;
cin >>n;
typedef complex<double> C;
	{
	fourindex_dense<rdm2AA,C,int> f(n),g(n);
	f.clear(); g.clear();
	NRMat<C> x(n*n,n*n);
	x.randomize(1.);
	for(int i=1; i<=n; ++i) for(int j=1; j<i; ++j) for(int k=1; k<=n; ++k) for(int l=1; l<k; ++l)
		{
		const C e= x((i-1)*n+j-1,(k-1)*n+l-1)+conj(x((k-1)*n+l-1,(i-1)*n+j-1)); //hermitian in the pairs
		f.set(i,j,k,l,e);
		if(i>k || (i==k && j>=l)) //each hermitian pair of elements once: through the other triangle and index order, in two halves
			{
			g.add(l,k,j,i,conj(e)*0.5);
			g.add(k,l,i,j,conj(e)*0.5);
			}
		}
	double errh=0,erra=0,errg=0;
	for(int i=1; i<=n; ++i) for(int j=1; j<=n; ++j) for(int k=1; k<=n; ++k) for(int l=1; l<=n; ++l)
		{
		errh=max(errh,abs(f(i,j,k,l)-conj(f(k,l,i,j))));
		erra=max(erra,abs(f(i,j,k,l)+f(j,i,k,l))+abs(f(i,j,k,l)+f(i,j,l,k)));
		errg=max(errg,abs(f(i,j,k,l)-g(i,j,k,l)));
		}
	const NRMat<C> m(f);
	Tensor<C> t=fourindex2tensor(f);
	fourindex_dense<rdm2AA,C,int> ff;
	tensor2fourindex(t,ff);
	cout <<"rdm2AA complex: hermiticity "<<errh<<" antisymmetry "<<erra<<" set against add "<<errg<<" matrix of pairs hermitian "<<(m-m.transpose(true)).norm()<<" tensor round trip "<<(f-ff).norm()<<" norm "<<f.norm()<<endl;
	fourindex_dense<antisymtwoelectronrealdirac,C,int> s(n);
	s.clear();
	s.set(2,1,n,1,C(1.,2.));
	cout <<"antisymtwoelectronrealdirac complex stays symmetric: "<<s(n,1,2,1)<<" rdm2AA: ";
	f.clear(); f.set(2,1,n,1,C(1.,2.));
	cout <<f(n,1,2,1)<<" "<<f(2,1,n,1)<<" "<<f(1,2,n,1)<<endl;
	}
	{
	fourindex_dense<rdm2AB,C,int> f(n),g(n);
	f.clear(); g.clear();
	NRMat<C> x(n*n,n*n);
	x.randomize(1.);
	for(int i=1; i<=n; ++i) for(int j=1; j<=n; ++j) for(int a=1; a<=n; ++a) for(int b=1; b<=n; ++b)
		{
		const C e= x((j-1)*n+i-1,(b-1)*n+a-1)+conj(x((b-1)*n+a-1,(j-1)*n+i-1));
		f.set(i,j,a,b,e);
		g.add(a,b,i,j,conj(e)*((i==a&&j==b)?1.:0.5)); //every off-diagonal element is visited twice
		}
	double errh=0,errg=0;
	for(int i=1; i<=n; ++i) for(int j=1; j<=n; ++j) for(int a=1; a<=n; ++a) for(int b=1; b<=n; ++b)
		{
		errh=max(errh,abs(f(i,j,a,b)-conj(f(a,b,i,j))));
		errg=max(errg,abs(f(i,j,a,b)-g(i,j,a,b)));
		}
	const NRMat<C> m(f);
	Tensor<C> t=fourindex2tensor(f);
	fourindex_dense<rdm2AB,C,int> ff;
	tensor2fourindex(t,ff);
	cout <<"rdm2AB complex: hermiticity "<<errh<<" set against add "<<errg<<" matrix of pairs hermitian "<<(m-m.transpose(true)).norm()<<" tensor round trip "<<(f-ff).norm()<<" norm "<<f.norm()<<endl;
	fourindex_dense<antisymtwoelectronrealdiracAB,C,int> s(n);
	s.clear();
	s(1,2,n,1)=C(1.,2.);
	f.clear(); f.set(1,2,n,1,C(1.,2.));
	cout <<"antisymtwoelectronrealdiracAB complex stays symmetric: "<<s(n,1,1,2)<<" rdm2AB: "<<f(n,1,1,2)<<" "<<f(1,2,n,1)<<endl;
	}
	{
	fourindex_dense<rdm2AA,double,int> f(n);
	fourindex_dense<antisymtwoelectronrealdirac,double,int> s(n);
	fourindex_dense<rdm2AB,double,int> fb(n);
	fourindex_dense<antisymtwoelectronrealdiracAB,double,int> sb(n);
	f.clear(); s.clear(); fb.clear(); sb.clear();
	NRMat<double> x(n*n,n*n);
	x.randomize(1.);
	for(int i=1; i<=n; ++i) for(int j=1; j<=n; ++j) for(int k=1; k<=n; ++k) for(int l=1; l<=n; ++l)
		{
		const double e=x((i-1)*n+j-1,(k-1)*n+l-1);
		f.add(i,j,k,l,e); s.add(i,j,k,l,e); fb.add(i,j,k,l,e); sb(i,j,k,l)+=e;
		}
	double err=0;
	for(int i=1; i<=n; ++i) for(int j=1; j<=n; ++j) for(int k=1; k<=n; ++k) for(int l=1; l<=n; ++l) err=max(err,abs(f(i,j,k,l)-s(i,j,k,l))+abs(fb(i,j,k,l)-sb(i,j,k,l)));
	cout <<"real: rdm2AA and rdm2AB against the base types "<<err<<" "<<(f-s).norm()<<" "<<(fb-sb).norm()<<endl;
	}
	{
	fourindex<int,C> a(n);
	a.setsymmetry(rdm2AA);
	a.add(2,1,n,1,C(1.,2.));
	fourindex<int,C>::piterator p;
	int cnt=0;
	for(p=a.pbegin(); p.notend(); ++p) {cout <<" "<<p->index.indiv.i<<p->index.indiv.j<<p->index.indiv.k<<p->index.indiv.l<<":"<<p->elem; ++cnt;}
	cout <<" <- "<<cnt<<" equivalent elements of rdm2AA\n";
	a.setsymmetry(rdm2AB);
	for(p=a.pbegin(); p.notend(); ++p) cout <<" "<<p->index.indiv.i<<p->index.indiv.j<<p->index.indiv.k<<p->index.indiv.l<<":"<<p->elem;
	cout <<" <- rdm2AB\n";
	a.setsymmetry(antisymtwoelectronrealdiracAB);
	for(p=a.pbegin(); p.notend(); ++p) cout <<" "<<p->index.indiv.i<<p->index.indiv.j<<p->index.indiv.k<<p->index.indiv.l<<":"<<p->elem;
	cout <<" <- antisymtwoelectronrealdiracAB\n";
	}
}

if(0) //column_factorize: product form a = P E_1...E_n rebuilt and compared, determinant, a matrix which needs pivoting, the product form of the inverse
{
int n;
cin >>n;
typedef complex<double> C;
for(int test=0; test<3; ++test)
	{
	NRMat<C> a(n,n);
	a.randomize(1.);
	if(test==1 && n>1) a(0,0)=0; //zero leading minor
	if(test==2) {a.clear(); for(int i=0; i<n; ++i) a(i,n-1-i)=1.;} //permutation matrix
	NRMat<C> t(a);
	t.copyonwrite();
	NRPerm<int> p;
	C det=column_factorize(t,p);
	NRMat<C> prod(n,n), inv(n,n);
	prod.clear(); inv.clear();
	for(int i=0; i<n; ++i) prod(i,i)=inv(i,i)=1.;
	for(int k=n-1; k>=0; --k) //prod = E_k prod
		for(int j=0; j<n; ++j)
			{
			const C x=prod(k,j);
			for(int i=0; i<n; ++i) if(i==k) prod(i,j)=t(k,k)*x; else prod(i,j)+=t(i,k)*x;
			}
	for(int k=0; k<n; ++k) //inv = E_k^-1 inv
		for(int j=0; j<n; ++j)
			{
			const C x=inv(k,j)/t(k,k);
			for(int i=0; i<n; ++i) if(i==k) inv(i,j)=x; else inv(i,j)-=t(i,k)*x;
			}
	NRMat<C> b(a);
	b.copyonwrite();
	cout <<"test "<<test<<" pivoted "<<!p.is_identity()<<" product form error "<<(prod.permuted_rows(p)-a).norm()<<" inverse error "<<(inv*a.permuted_rows(p,true)-1.).norm()<<" relative determinant error "<<abs(det/determinant(b)-1.)<<endl;
	}
NRMat<double> ar(n,n);
ar.randomize(1.);
NRMat<double> tr(ar), br(ar);
tr.copyonwrite(); br.copyonwrite();
NRPerm<int> p;
cout <<"real relative determinant error "<<abs(column_factorize(tr,p)/determinant(br)-1.)<<endl;
}

if(0) //diagonalize_kramers: residual, orthonormality, exact pairing of the eigenvectors, eigenvalues against the plain diagonalization, a degenerate case
{
int n;
cin >>n;
typedef complex<double> C;
NRMat<C> m(2*n,2*n);
for(int i=0;i<n;++i) for(int j=i;j<n;++j) //random hermitian matrix with the structure [[A,B],[-B^*,A^*]]
	{
	C x(RANDDOUBLE()-.5,RANDDOUBLE()-.5), y(RANDDOUBLE()-.5,RANDDOUBLE()-.5);
	if(i==j) {x=C(x.real(),0); y=0;}
	m(i,j)=x; m(j,i)=conj(x); m(n+i,n+j)=conj(x); m(n+j,n+i)=x;
	m(i,n+j)=y; m(j,n+i)= -y; m(n+i,j)= -conj(y); m(n+j,i)=conj(y);
	}
for(int pass=0; pass<2; ++pass)
	{
	NRMat<C> v(m);
	NRVec<double> w;
	diagonalize_kramers(v,w);
	NRMat<C> mv=m*v, o(2*n,2*n);
	o.gemm(0.,v,'c',v,'n',1.);
	double res=0,ort=0,pairing=0,eig=0;
	for(int i=0;i<2*n;++i) for(int l=0;l<2*n;++l) {res=max(res,abs(mv(l,i)-w[i%n]*v(l,i))); ort=max(ort,abs(o(l,i)-(i==l?1.:0.)));}
	for(int i=0;i<n;++i) for(int l=0;l<n;++l) pairing=max(pairing,max(abs(v(l,n+i)+conj(v(n+l,i))),abs(v(n+l,n+i)-conj(v(l,i)))));
	NRMat<C> mm(m);
	NRVec<double> ww(2*n);
	diagonalize(mm,ww);
	for(int i=0;i<n;++i) eig=max(eig,max(abs(w[i]-ww[2*i]),abs(w[i]-ww[2*i+1])));
	cout <<(pass?"degenerate":"random")<<" residual "<<res<<" orthonormality "<<ort<<" pairing "<<pairing<<" eigenvalues "<<eig<<endl;
	//second pass: the same eigenvectors with every eigenvalue repeated three times
	NRMat<C> d(2*n,2*n), t(2*n,2*n);
	d.clear();
	for(int i=0;i<n;++i) d(i,i)=d(n+i,n+i)=(double)(i/3);
	t.gemm(0.,v,'n',d,'n',1.);
	m.gemm(0.,t,'n',v,'c',1.);
	}
}

if(0) //NRSMat::norm with fullsquare against the norm of the full matrix, with and without the scalar, real and complex; the default unchanged
{
int n;
cin >>n;
typedef complex<double> C;
NRSMat<double> sr(n);
sr.randomize(1.);
NRSMat<C> sc(n);
sc.randomize(1.);
NRSMat<float> sf(n);
sf.randomize(1.);
NRSMat<complex<float> > scf(n);
scf.randomize(1.);
cout.precision(3);
cout <<scientific<<"real "<<sr.norm(0.,true)-NRMat<double>(sr).norm()<<" "<<sr.norm(.3,true)-NRMat<double>(sr).norm(.3)<<endl;
cout <<"complex "<<sc.norm(C(0,0),true)-NRMat<C>(sc).norm()<<" "<<sc.norm(C(.3,0),true)-NRMat<C>(sc).norm(C(.3,0))<<endl;
cout <<"float "<<sf.norm(0.f,true)-NRMat<float>(sf).norm()<<" complex float "<<scf.norm(complex<float>(0,0),true)-NRMat<complex<float> >(scf).norm()<<endl;
double packed=0;
for(int i=0;i<n;++i) for(int j=0;j<=i;++j) packed+=sr(i,j)*sr(i,j);
cout <<"default (packed data) "<<sr.norm()-sqrt(packed)<<" "<<sr.norm(0.,false)-sqrt(packed)<<endl;
sr*=1e-10;
for(int i=0;i<n;++i) sr(i,i)+=1.;
cout <<"nearly unit matrix, scalar 1: "<<sr.norm(1.,true)<<" relative error "<<sr.norm(1.,true)/NRMat<double>(sr).norm(1.)-1.<<endl;
}

if(0) //complex NRSMat: hermitian in all routines except the element access, checked against the full NRMat (and a real one for the conventions)
{
int n;
cin >>n;
typedef complex<double> C;
NRSMat<C> s(n);
s.randomize(1.);
const NRMat<C> a(s);
NRSMat<double> sr(n);
sr.randomize(1.);
const NRMat<double> ar(sr);
cout <<"nonhermiticity of the conversion "<<(a-a.transpose(true)).norm()<<endl;
ostringstream os;
os.precision(17);
os<<s;
istringstream is(os.str()),is2(os.str());
NRMat<C> a2;
is>>a2;
NRSMat<C> s2;
is2>>s2;
cout <<"operator<< "<<(a2-a).norm()<<" operator>> "<<(s2-s).norm()<<endl;
NRPerm<int> p(n);
p.randomize();
cout <<"permuted real "<<(NRMat<double>(sr.permuted(p))-ar.permuted_both(p,p)).norm()<<" "<<(NRMat<double>(sr.permuted(p,true))-ar.permuted_both(p,p,true)).norm();
cout <<" complex "<<(NRMat<C>(s.permuted(p))-a.permuted_both(p,p)).norm()<<" "<<(NRMat<C>(s.permuted(p,true))-a.permuted_both(p,p,true)).norm()<<endl;
NRVec<int> sel(n/2+1);
for(int i=0; i<sel.size(); ++i) sel[i]=p[i+1]-1; //not ascending
NRSMat<C> sub=s.submatrix(sel);
cout <<"submatrix "<<(NRMat<C>(sub)-a.submatrix(sel,sel)).norm();
NRSMat<C> t(n);
t.randomize(1.);
NRMat<C> b(t);
sub.randomize(1.);
t.storesubmatrix(sel,sub);
b.storesubmatrix(sel,sel,NRMat<C>(sub));
cout <<" storesubmatrix "<<(NRMat<C>(t)-b).norm()<<endl;
cout <<"rsum real "<<(sr.rsum()-ar.rsum()).norm()<<" complex "<<(s.rsum()-a.rsum()).norm()<<" csum real "<<(sr.csum()-ar.csum()).norm()<<" complex "<<(s.csum()-a.csum()).norm()<<endl;
}

if(0) //NRMat::orthonormalize: four types, rows and columns, unit and general metric, removal of dependent vectors by thr, completion of a basis
{
int n,m;
cin >>n>>m; //n vectors of length m, 8<=n<=m
cout.precision(2);
cout <<scientific;
orthotest<double>("double",n,m);
orthotest<complex<double> >("complex<double>",n,m);
orthotest<float>("float",n,m);
orthotest<complex<float> >("complex<float>",n,m);
}

if(0) //singular_decomposition with s between min(m,n) and max(m,n) elements: zero padding; four types
{
cout.precision(2);
cout <<scientific;
const int dims[3][2]={{5,3},{3,6},{4,4}};
for(int d=0; d<3; ++d)
	{
	svdpadtest<double>("double",dims[d][0],dims[d][1]);
	svdpadtest<complex<double> >("complex<double>",dims[d][0],dims[d][1]);
	svdpadtest<float>("float",dims[d][0],dims[d][1]);
	svdpadtest<complex<float> >("complex<float>",dims[d][0],dims[d][1]);
	}
}

if(1) //testbed of the VQE methods, the problem provides capabilities (OptMetric, OptTrigonometric, OptHessian)
{
int seed;
int f=open("/dev/random",O_RDONLY);
if(sizeof(int)!=read(f,&seed,sizeof(int))) laerror("cannot read /dev/random");
close(f);
srand(seed);

int n;
cin >>n;
NRVec<double> x(n);
x.randomize(1.);
//testproblem_vqe<double> problem; //needs an even dimension
testproblem_vqe_constrained<double> problem; //with the constraint sum_i z_i >= 0 (OptConstraints), for COBYLA
ParameterShift<double> psproblem(&problem); //gradient by the parameter-shift rule from function values only
//QNG_hyperparameters<double> param; //tested
//Rotosolve_hyperparameters<double> param; //tested
Cobyla_hyperparameters<double> param;
param.my_maxstep=2000;
param.my_f_thr=1e-6;
param.my_x_thr=1e-3;
//param.my_g_thr=1e-3; //gradient methods
cout << "initial " <<x<<endl;
//QNG_Optimizer<double> o; //tested
//Rotosolve_Optimizer<double> o; //tested
Cobyla_Optimizer<double> o;
//gradient_hyperparameters<double> achieved; //gradient methods
hyperparameters<double> achieved; //derivative-free methods
optresult<double> res=o.minimize(&problem,x,&param,&achieved);
//optresult<double> res=o.minimize(&psproblem,x,&param,&achieved); //gradient methods with parameter-shift gradients
cout << "optimized " <<x<<endl;
//cout << "converged "<<res.converged<<" f= "<<res.f<<" iterations "<<achieved.my_maxstep<<" function evaluations "<<achieved.my_maxfunc<<" last df "<<achieved.my_f_thr<<" last dx "<<achieved.my_x_thr<<" |g| "<<achieved.my_g_thr<<endl; //gradient methods
cout << "converged "<<res.converged<<" f= "<<res.f<<" iterations "<<achieved.my_maxstep<<" function evaluations "<<achieved.my_maxfunc<<" last df "<<achieved.my_f_thr<<" last dx "<<achieved.my_x_thr<<endl; //derivative-free methods
double r=problem.funcgrad(x,NULL);
cout <<r<<endl;
}

}//main
