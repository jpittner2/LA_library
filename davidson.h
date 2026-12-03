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
#ifndef _davidson_h
#define _davidson_h
#include "vec.h"
#include "smat.h"
#include "mat.h"
#include "sparsemat.h"
#include "nonclass.h"
#include "auxstorage.h"
#include <utility>
#include <limits>

namespace LA {

//Davidson diagonalization of real symmetric matrix (modified Lanczos), works also for right eigenvectors on non-symmetric matrix
//matrix can be any class which has nrows(), ncols(), diagonalof(), issymmetric(), and gemv() available
//does not even have to be explicitly stored - direct CI
//therefore the whole implementation must be a template in a header
//Note that for efficiency in a direct CI case the diagonalof() should cache its result


//works for complex hermitian too, but does not converge so well for more than 1 root
//trans ('n','t','c') is passed to gemv(): the eigenproblem of the transposed or hermitean conjugated matrix gives the left eigenvectors
//the type E of eivals selects what is done for a non-symmetric matrix:
//real E: only the real eigenvalues are followed, complex ones are skipped (sorted behind the real ones)
//complex E, real T: all eigenvalues ordered by the real part; a complex pair a+-ib has the eigenvector u+-iv stored as two real vectors
//u,v (first the eigenvalue with b>0) normalized to |u|^2+|v|^2=1; if the pair is cut by nroots, only u is returned
//complex E, complex T: general complex (non-hermitean) matrix, eigenvalues ordered by the real part
//if the subspace generated from the start vector becomes invariant (tiny matrices, symmetry blocks), the correction vector vanishes:
//the root is then exact and the next one is processed; if the invariant subspace has fewer than nroots eigenvalues, the method
//continues with a random vector (with a warning), so that eigenvalues of other blocks than that of the start vector are found too


//Davidson algorithm: J. Comput. Phys. 17, 87 (1975)


template <typename T, typename Matrix, typename E>
void davidson(const Matrix &bigmat, NRVec<E> &eivals, NRVec<T> *eivecs, const char *eivecsfile, 
		int nroots=1,  const bool verbose=0, const double eps=LA_precision<typename LA_traits<T>::normtype>::eigensolver_eps(),
	 	const bool incore=1, int maxit=100, const int maxkrylov = 500,
		void (*initguess)(NRVec<T> &)=NULL, const typename LA_traits<T>::normtype *target=NULL, const char trans='n')
{
bool flag=0;
bool warned=0; //the warning about a vanishing correction vector is printed once
if(trans!='n' && trans!='N' && trans!='t' && trans!='T' && trans!='c' && trans!='C') laerror("illegal trans in davidson");
const bool cplx = LA_traits<E>::is_complex() && !bigmat.issymmetric(); //complex eigenvalues are possible and wanted
const bool pairs = cplx && !LA_traits<T>::is_complex(); //complex eigenvector of a real matrix as two real vectors
if(!bigmat.issymmetric() && LA_traits<T>::is_complex() && !cplx) laerror("complex eivals needed for a non-hermitean complex matrix in davidson");
int n=bigmat.nrows();
if ( n!= (int)bigmat.ncols()) laerror("non-square matrix in davidson");
if(eivals.size()<nroots) laerror("too small eivals dimension in davidson");

NRVec<T> vec1(n),vec2(n);
NRMat<T> smallH(maxkrylov,maxkrylov),smallS(maxkrylov,maxkrylov),smallV;
NRVec<typename LA_traits<T>::normtype> r(maxkrylov),ri(maxkrylov);
ri=0;
NRVec<T> *v0,*v1;
AuxStorage<T> *s0,*s1;

if(incore)
	{
	v0 = new NRVec<T>[maxkrylov];
	v1 = new NRVec<T>[maxkrylov];
	}
else
	{
	s0 = new AuxStorage<T>;
	s1 = new AuxStorage<T>;
	}

int i,j;

//NO, we will restart, maxit can be bigger if(maxkrylov<maxit) maxit=maxkrylov;
if(nroots>=maxkrylov) nroots =maxkrylov-1;
int  nroot=0;
int oldnroot;
smallS=0;
smallH=0;     


//default guess based on lowest diagonal element of the matrix
if(initguess) initguess(vec1);
else
	{
	const T *diagonal = bigmat.diagonalof(vec2,false,true);
	typename LA_traits<T>::normtype t=1e100; int i,j;  
	vec1=0;
	for(i=0, j= -1; i<n; ++i) if(LA_traits<T>::realpart(diagonal[i])<t) {t=LA_traits<T>::realpart(diagonal[i]); j=i;}
	vec1[j]=1;
	}

//init Krylov matrices
bigmat.gemv(0,vec2,trans,1,vec1); //avoid bigmat.operator*(vec), since that needs to allocate another n-sized vector
smallH(0,0) = vec1*vec2;
smallS(0,0) = vec1*vec1;
int krylovsize = 0;
if(incore) v0[0]=vec1; else s0->put(vec1,0); 
if(incore) v1[0]=vec2; else s1->put(vec2,0);


//iterative Davidson loop
int it;
for(it=0; it<maxit; ++it)
{
if(it>0) //if this is the first iteration just need to diagonalise the matrix
	{
	//update reduced overlap matrix
	if(incore) v0[krylovsize]=vec1; else s0->put(vec1,krylovsize);
	for(j=0; j<krylovsize; ++j)
		{
		if(!incore) s0->get(vec2,j);
            	smallS(krylovsize,j) = vec1*(incore?v0[j]:vec2);
		smallS(j,krylovsize) = LA_traits<T>::conjugate(smallS(krylovsize,j));
		}
        smallS(krylovsize,krylovsize) = vec1*vec1;
	bigmat.gemv(0,vec2,trans,1,vec1);
	if(incore) v1[krylovsize]=vec2; else s1->put(vec2,krylovsize);

	//update reduced hamiltonian matrix
        smallH(krylovsize,krylovsize) = vec1*vec2;
	for(j=0; j<krylovsize; ++j)
		{
		if(!incore) s0->get(vec1,j);
		smallH(j,krylovsize) = (incore?v0[j]:vec1)*vec2;
            	if(bigmat.issymmetric()) smallH(krylovsize,j) = LA_traits<T>::conjugate(smallH(j,krylovsize)); //hermitian
		}
	if(!bigmat.issymmetric())
		{
		if(!incore) s0->get(vec1,krylovsize);
		for(j=0; j<krylovsize; ++j)
			{
			if(!incore) s1->get(vec2,j);
			smallH(krylovsize,j) = incore? v0[krylovsize]*v1[j] :vec1*vec2;
			}
		}
	}
smallV=smallH;
NRMat<T> smallSwork=smallS;
if(bigmat.issymmetric()) 
	{
	diagonalize(smallV,r,1,1,krylovsize+1,&smallSwork,1); //for symmetric matrix they have already been sorted to ascending order in lapack
	}
else 
	{
	NRVec<T> beta(krylovsize+1);
	NRMat<T> scratch;
	scratch=smallV;
	gdiagonalize(scratch, r, ri,NULL, &smallV, 1, krylovsize+1, cplx?0:2, 0, &smallSwork, &beta);
	for(int i=0; i<=krylovsize; ++i)
		{
		typename LA_traits<T>::complextype z(r[i],ri[i]);
		z/=beta[i];
		r[i]=z.real(); ri[i]=z.imag();
		}
	}

if(target||cplx) //resort eigenpairs by distance from the target or complex ones by the real part; the two vectors of a complex pair stay together
	{
	NRVec<typename LA_traits<T>::normtype> key(krylovsize+1);
	NRVec<int> first(krylovsize+1);
	int nkey=0;
	for(int i=0; i<=krylovsize; ++i)
		{
		first[nkey]=i;
		key[nkey++] = target? (cplx? abs(typename LA_traits<T>::complextype(r[i] - *target,ri[i])) : abs(r[i] - *target)) : r[i];
		if(pairs && ri[i]!=0) {r[i+1]=r[i]; ri[i+1]= -ri[i]; ++i;} //exactly conjugated, lost in the division by beta
		}
	key.resize(nkey,true);
	NRPerm<int> p(nkey);
	key.sort(0,p);
	
	NRVec<typename LA_traits<T>::normtype> rp(maxkrylov),rip(maxkrylov);
	rip=0; //elements beyond the present dimension are used later for a symmetric matrix, where ri is not recomputed
	NRMat<T> smallVp(maxkrylov,maxkrylov);
	int k=0;
	for(int i=0; i<nkey; ++i)
		{
		int l=first[p[i+1]-1];
		for(int m= (pairs && ri[l]!=0)?2:1; m>0; --m,++l,++k)
			{
			rp[k]= r[l];
			rip[k]= ri[l];
			for(int j=0; j<=krylovsize; ++j) smallVp(j,k) = smallV(j,l);
			}
		}
	r = rp;
	ri = rip;
	smallV = smallVp;
	}

typename LA_traits<T>::normtype eival_n=r[nroot];
oldnroot=nroot;
typename LA_traits<T>::normtype test=std::abs(smallV(krylovsize,nroot));
if(pairs && ri[nroot]!=0) test=std::max(test,std::abs(smallV(krylovsize,nroot+1))); //both vectors of a complex pair
//std::cout <<"NROOT = "<<nroot<<" TEST = "<<test<<std::endl;
if(test>100.)
	{
	std::cout <<"Divergence in Davidson\n";
	flag=1;
	goto finished;
	}
if(test<eps) nroot+= (pairs && ri[nroot]!=0)?2:1;
if(it==0) nroot = 0;
for(int iroot=0; iroot<=std::min(krylovsize,nroots-1); ++iroot)
	{
        test = std::abs(smallV(krylovsize,iroot));
        if(test>eps) nroot=std::min(nroot,(pairs && ri[iroot]<0)?iroot-1:iroot); //return to previous root
        if(verbose && iroot<=std::max(oldnroot,nroot)) 
		{
		std::cout <<"Davidson: iter="<<it <<" dim="<<krylovsize<<" root="<<iroot<<" eigenvalue="<<r[iroot]<<"\n";
		std::cout.flush();
		}
	}

if(verbose && nroot>oldnroot) {std::cout <<"root no. "<<oldnroot<<" converged\n"; std::cout.flush();}
if (nroot>=nroots) goto converged;
if (it==maxit-1) break; //not converged

if (krylovsize==maxkrylov-1) //restart, krylov space exceeded
	{
	if(nroot!=0) {flag=1; goto finished;}
	smallH=0;
	smallS=0;
	vec1=0;
	for(i=0; i<=krylovsize; ++i)
		{
		if(!incore) s0->get(vec2,i);
                vec1.axpy(smallV(i,0),incore?v0[i]:vec2);
		}
	if(!incore) s0->put(vec1,0);
	vec1.normalize();
        krylovsize = 0;
	continue;
	}

//generate the update vector
update:
vec1=0;
{
//complex pair a+-ib with the eigenvector u+-iv in columns nroot,nroot+1: residuals A u - a u + b v and A v - a v - b u, the less converged one is taken
const bool pair= pairs && ri[nroot]!=0;
const int m= (pair && std::abs(smallV(krylovsize,nroot+1))>std::abs(smallV(krylovsize,nroot)))?nroot+1:nroot;
T eival=r[m];
LA_traits<T>::setimagpart(eival,ri[m]); //does nothing for real T
for(j=0; j<=krylovsize; ++j)
	{
	if(!incore) s0->get(vec2,j);
        vec1.axpy(-eival*smallV(j,m),incore?v0[j]:vec2);
	if(pair) vec1.axpy((m==nroot?ri[nroot]:-ri[nroot])*smallV(j,2*nroot+1-m),incore?v0[j]:vec2);
	if(!incore) s1->get(vec2,j);
        vec1.axpy(smallV(j,m),incore?v1[j]:vec2);
	}
}

{
const T *diagonal = bigmat.diagonalof(vec2,false,true);
eival_n = r[nroot];
for(i=0; i<n; ++i)
	{
	typename LA_traits<T>::normtype denom = LA_traits<T>::realpart(diagonal[i]) - eival_n;
        denom = denom<0?-std::max((typename LA_traits<T>::normtype)0.1,std::abs(denom)):std::max((typename LA_traits<T>::normtype)0.1,std::abs(denom));
        vec1[i] /= denom;
	}
}

//orthogonalise to previous vectors
orthogonalize:
typename LA_traits<T>::normtype vnorm= vec1.norm();
if(vnorm==0.) 
	{
	if(!warned) {std::cout<<"Davidson: warning: zero Krylov vector encountered\n"; std::cout.flush(); warned=1;}
	goto nextroot; //Zero Krylov vector - the current root is exact
	}
else
{
vec1 *= (1./vnorm);
//full Gram-Schmidt sweeps, repeated if the norm dropped below 1/sqrt(2) (strong cancellation would lose orthogonality)
typename LA_traits<T>::normtype vnorm2;
int sweep=0;
do	{
	for(j=0; j<=krylovsize; ++j)
		{
	        if(!incore) s0->get(vec2,j);
		 // For COMPLEX the order matters, the first one gets conjuagted, changed vec1 to the right!
          	T ab = (incore?v0[j]:vec2)*vec1 /smallS(j,j);
            	vec1.axpy(-ab,incore?v0[j]:vec2);
		}
	vnorm2 = vec1.norm();
	if(vnorm2<=1000*std::numeric_limits<typename LA_traits<T>::normtype>::epsilon()) //of the norm 1 before the sweep
		{
		if(!warned) {std::cout<<"Davidson: warning: zero residual in orthogonalization\n"; std::cout.flush(); warned=1;}
		goto nextroot; //nothing remained after orthogonalization, appending the normalized rounding noise would make smallS singular
		}
	vec1 *= (1./vnorm2);
	} while (vnorm2<0.7 && ++sweep<3);
}

//here it is possible to apply some purification procedure if the eivector has to fulfill other conditions
//vec1.normalize(); //after the purification

++krylovsize; //enlarge Krylov space
continue;

nextroot: //the correction of the current root vanished: the root is exact in this subspace, continue with the next root
nroot+= (pairs && ri[nroot]!=0)?2:1;
if(nroot>=nroots) goto converged;
if(nroot<=krylovsize) goto update;
//the subspace is invariant and has fewer than nroots eigenvalues: continue with an arbitrary vector, as lanczos does
if(krylovsize+1>=n) {std::cout <<"Davidson: nroots is larger than the dimension of the matrix\n"; break;}
std::cout<<"Davidson: warning: invariant subspace with fewer than nroots eigenvalues, continuing with a random vector\n";
std::cout.flush();
vec1.randomize(1.);
goto orthogonalize;
}
flag=1;
goto finished;

converged:
AuxStorage<typename LA_traits<T>::elementtype> *ev;
if(eivecsfile) ev = new AuxStorage<typename LA_traits<T>::elementtype>(eivecsfile);
if(verbose) {std::cout << "Davidson converged in "<<it<<" iterations.\n"; std::cout.flush();}
for(nroot=0; nroot<nroots; ++nroot)
	{
        eivals[nroot]=r[nroot];
	LA_traits<E>::setimagpart(eivals[nroot],ri[nroot]); //does nothing for real E
	if(eivecs || eivecsfile)
		{
		vec1=0;
		for(j=0; j<=krylovsize; ++j )
			{
            		if(!incore) s0->get(vec2,j);
			vec1.axpy(smallV(j,nroot),incore?v0[j]:vec2);
			}
		if(pairs && ri[nroot]!=0) //both real vectors of a complex eigenvector get the same factor
			{
			const int p= ri[nroot]>0?nroot:nroot-1;
			typename LA_traits<T>::normtype t=0;
			for(i=0; i<=krylovsize; ++i) for(j=0; j<=krylovsize; ++j) t+= LA_traits<T>::realpart(smallS(i,j)*(smallV(i,p)*smallV(j,p)+smallV(i,p+1)*smallV(j,p+1)));
			vec1 *= 1./std::sqrt(t);
			}
		else vec1.normalize();
        	if(eivecs) eivecs[nroot]|=vec1;
		if(eivecsfile)
			{
			ev->put(vec1,nroot);
			}
		}
	}

if(eivecsfile) delete ev;

finished:
if(incore) {delete[] v0; delete[] v1;}
else  {delete s0; delete s1;}

if(flag) laerror("no convergence in davidson");
} //davidson


//-----------------------------------------------------------------------------------------------------------------------
//Block Davidson method: several correction vectors are added to the subspace in each iteration
//(Davidson 1975 and Liu's simultaneous expansion method, see the manual)
//
//Helper functions which choose at compile time what the classes of the caller can do. The technique (C++11):
//a function template declared with a trailing return type   auto f(args) -> decltype(expression, type())
//has the return type "type" (decltype of a comma expression is the type of its last operand), but the compiler must be able
//to compile "expression" with the given template arguments; if it cannot, it is not an error, this function template
//is silently left out of the candidates of the call ("substitution failure is not an error", SFINAE).
//Two such functions differ in the type of the last dummy argument, int and long; they are called with the constant 0,
//which is an int, so that the first one is preferred whenever it exists, and the second one is the fallback.
//std::declval<X>() stands for "some object of type X" inside decltype, where nothing is evaluated.

//product of the matrix with nvec vectors, y[i] = op(A) x[i]; returns true if it was done by one call
//the first function exists only if the matrix class has a block gemv with the vectors as ROWS of matrices,
//gemv(const T beta, NRMat<T> &r, const char trans, const T alpha, const NRMat<T> &x) const, the second one repeats the simple gemv
template<typename T, typename Matrix>
auto block_gemv(const Matrix &bigmat, NRVec<T> *y, const char trans, const NRVec<T> *x, const int nvec, int)
	-> decltype(bigmat.gemv((T)0,std::declval<NRMat<T> &>(),trans,(T)1,std::declval<const NRMat<T> &>()), bool())
{
const int n=x[0].size();
NRMat<T> xm(nvec,n),ym(nvec,n);
for(int i=0; i<nvec; ++i) xm.rowset(x[i],i);
bigmat.gemv((T)0,ym,trans,(T)1,xm);
for(int i=0; i<nvec; ++i) y[i]=ym.row(i);
return true;
}

template<typename T, typename Matrix>
bool block_gemv(const Matrix &bigmat, NRVec<T> *y, const char trans, const NRVec<T> *x, const int nvec, long)
{
for(int i=0; i<nvec; ++i)
	{
	y[i].resize(x[i].size()); //detaches from a stored vector
	bigmat.gemv((T)0,y[i],trans,(T)1,x[i]);
	}
return false;
}

//call of the initial guess, which can be a function, a functor or a lambda taking (NRVec<T> &v, int i) for the i-th start vector
//(returns true), or only (NRVec<T> &v) as in davidson() (returns false); anything else does not compile
template<typename T, typename G>
auto callguess(G &g, NRVec<T> &v, const int i, int) -> decltype(g(v,i), bool()) {g(v,i); return true;}
template<typename T, typename G>
auto callguess(G &g, NRVec<T> &v, const int i, long) -> decltype(g(v), bool()) {g(v); return false;}
template<typename T>
inline bool callguess(long, NRVec<T> &v, const int i, int) {return false;} //for a literal NULL, never executed

//was a guess given? overloads for a functor or lambda, a pointer to function (more specialized, so it is preferred for pointers) and NULL
template<typename G>
inline bool hasguess(const G &g) {return true;}
template<typename G>
inline bool hasguess(G *g) {return g!=NULL;}
inline bool hasguess(long) {return false;}

//call of the optional operator of block_davidson which replaces a vector by its Kramers partner K v (see there);
//whether it was given is tested by hasguess()
template<typename T, typename K>
auto callkramers(K &k, NRVec<T> &v) -> decltype(k(v), void()) {v.copyonwrite(); k(v);}
template<typename T>
inline void callkramers(long, NRVec<T> &v) {} //for a literal NULL, never executed

//the vectors of an iterative method, kept in memory or in a scratch file
template<typename T>
class krylovvectors
	{
	NRVec<T> *v;
	AuxStorage<T> *s;
	const int nmax;
public:
	krylovvectors(const int n, const bool incore) : v(incore?new NRVec<T>[n]:NULL), s(incore?NULL:new AuxStorage<T>), nmax(n) {};
	~krylovvectors() {delete[] v; delete s;};
	krylovvectors(const krylovvectors &) = delete;
	krylovvectors & operator=(const krylovvectors &) = delete;
	const NRVec<T> &get(const int i, NRVec<T> &buf) const {if(v) return v[i]; s->get(buf,i); return buf;}; //buf must have the right size, it is used only with the file
	void put(const NRVec<T> &x, const int i) {if(v) v[i]=x; else s->put(x,i);}; //in memory the data are shared with x
	void transform(const NRMat<T> &c, const int nold, const int nnew, NRVec<T> &work, NRVec<T> &buf); //v_i := sum_{j<nold} v_j c(j,i) for i<nnew
	};

template<typename T>
void krylovvectors<T>::transform(const NRMat<T> &c, const int nold, const int nnew, NRVec<T> &work, NRVec<T> &buf)
{
NRVec<T> *vnew= v? new NRVec<T>[nmax] : NULL;
AuxStorage<T> *snew= v? NULL : new AuxStorage<T>;
for(int i=0; i<nnew; ++i)
	{
	work.resize(buf.size()); //detaches from the vector stored before
	work.clear();
	for(int j=0; j<nold; ++j) work.axpy(c(j,i),get(j,buf));
	if(v) vnew[i]=work; else snew->put(work,i);
	}
delete[] v;
delete s;
v=vnew;
s=snew;
}


//orthonormalization of nc new vectors x to the k vectors of the basis v and to each other (Gram-Schmidt, repeated if the norm
//dropped much); linearly dependent ones are dropped, the accepted ones are moved to the beginning of x and their number is returned
//with kramers (see block_davidson; the basis then contains the partners of its vectors) the new vectors are orthogonalized also
//to the partners K x of the accepted ones, which are returned in kx
template<typename T, typename K=long>
int block_orthonormalize(const krylovvectors<T> &v, const int k, NRVec<NRVec<T> > &x, int nc, NRVec<T> &vec2, K kramers=0, NRVec<NRVec<T> > *kx=NULL)
{
typedef typename LA_traits<T>::normtype normtype;
const bool haskr=hasguess(kramers);
NRVec<normtype> nrm(nc);
for(int pass=0; pass<3; ++pass)
	{
	bool again=false;
	for(int i=0; i<nc; ++i) nrm[i]=x[i].norm();
	for(int j=0; j<k; ++j)
		{
		const NRVec<T> &vj=v.get(j,vec2);
		for(int i=0; i<nc; ++i)
			{
			T ab=vj*x[i]; //for complex the first one gets conjugated
			x[i].axpy(-ab,vj);
			}
		}
	int nnew=0;
	for(int i=0; i<nc; ++i)
		{
		for(int l=0; l<nnew; ++l)
			{
			T ab=x[l]*x[i];
			x[i].axpy(-ab,x[l]);
			if(haskr)
				{
				ab=(*kx)[l]*x[i];
				x[i].axpy(-ab,(*kx)[l]);
				}
			}
		normtype t=x[i].norm();
		if(t<=nrm[i]*10*std::numeric_limits<normtype>::epsilon()) continue;
		if(t<0.7*nrm[i]) again=true;
		x[i] *= 1/t;
		if(i>nnew) x[nnew].swap(x[i]);
		if(haskr)
			{
			(*kx)[nnew]=x[nnew];
			callkramers(kramers,(*kx)[nnew]);
			}
		++nnew;
		}
	nc=nnew;
	if(!again) break;
	}
return nc;
}

//Gram-Schmidt orthonormalization of the columns of the coefficient matrix q (k rows) in the subspace;
//linearly dependent columns are dropped, the matrix is reduced to the remaining ones and their number is returned
template<typename T>
int subspace_orthonormalize(NRMat<T> &q, const int k)
{
typedef typename LA_traits<T>::normtype normtype;
const int kk=q.ncols();
q.copyonwrite();
int nq=0;
for(int i=0; i<kk; ++i)
	{
	for(int pass=0; pass<2; ++pass) for(int l=0; l<nq; ++l)
		{
		T ab=0;
		for(int j=0; j<k; ++j) ab+= LA_traits<T>::conjugate(q(j,l))*q(j,i);
		for(int j=0; j<k; ++j) q(j,i) -= ab*q(j,l);
		}
	normtype t=0;
	for(int j=0; j<k; ++j) t+= LA_traits<T>::sqrabs(q(j,i));
	t=std::sqrt(t);
	if(t<=1000*std::numeric_limits<normtype>::epsilon()) continue; //linearly dependent
	for(int j=0; j<k; ++j) q(j,nq)=q(j,i)/t;
	++nq;
	}
if(nq<kk) q=q.submatrix(0,k-1,0,nq-1);
return nq;
}

//start vectors of the block methods, orthonormalized at once so that linearly dependent ones can be replaced:
//from the guess (an indexed one gives all of them, a simple one the first), the rest are unit vectors at the lowest diagonal
//elements (at the ones closest to the target); vec2 is a work vector of the dimension of the matrix
//with kramers (see block_davidson) they are orthogonal also to the partners K x of each other
template<typename T, typename Matrix, typename G, typename K=long>
void block_startvectors(const Matrix &bigmat, NRVec<NRVec<T> > &x, const int nstart, G &initguess, const typename LA_traits<T>::normtype *target, NRVec<T> &vec2, K kramers=0)
{
typedef typename LA_traits<T>::normtype normtype;
const int n=bigmat.nrows();
const bool haskr=hasguess(kramers);
NRVec<NRVec<T> > kx(haskr?nstart:0);
const T *diagonal=NULL;
bool indexed=true;
int nguess=0;
normtype lastkey=0;
int lastj= -1;
for(int m=0; m<nstart; )
	{
	x[m].resize(n);
	if(hasguess(initguess) && indexed && nguess<nstart) indexed=callguess(initguess,x[m],nguess++,0);
	else
		{
		//unit vector at the next lowest diagonal element
		if(!diagonal) diagonal = bigmat.diagonalof(vec2,false,true);
		int j= -1;
		normtype t=0;
		for(int i=0; i<n; ++i)
			{
			normtype key=LA_traits<T>::realpart(diagonal[i]);
			if(target) key=std::abs(key - *target);
			if(lastj>=0 && (key<lastkey || (key==lastkey && i<=lastj))) continue; //used already
			if(j<0 || key<t) {t=key; j=i;}
			}
		if(j<0) laerror("cannot find linearly independent start vectors of the block method");
		x[m].clear();
		x[m][j]=1;
		lastkey=t;
		lastj=j;
		}
	const normtype t0=x[m].norm();
	for(int pass=0; pass<2; ++pass) for(int l=0; l<m; ++l)
		{
		T ab=x[l]*x[m];
		x[m].axpy(-ab,x[l]);
		if(haskr)
			{
			ab=kx[l]*x[m];
			x[m].axpy(-ab,kx[l]);
			}
		}
	const normtype t=x[m].norm();
	if(t<=t0*10*std::numeric_limits<normtype>::epsilon()) continue; //linearly dependent on the previous ones
	x[m] *= 1/t;
	if(haskr)
		{
		kx[m]=x[m];
		callkramers(kramers,kx[m]);
		}
	++m;
	}
}


//Block Davidson diagonalization of a real symmetric or complex hermitean matrix, or of a non-symmetric (non-hermitean) one
//(right eigenvectors, left ones by trans). The type E of eivals selects what is returned for a non-symmetric matrix:
//complex E with real T = all eigenvalues ordered by the real part, a complex pair a+-ib as two roots with the eigenvector u+-iv
//in two real vectors u,v (|u|^2+|v|^2=1, each of the two residuals A u - a u + b v and A v - a v - b u is tested);
//real E = only the real eigenvalues of a real matrix are returned; the complex pairs which lie before the last returned real one
//are converged as well (otherwise real eigenvalues could be missed), they are only not returned;
//complex E and T = general complex matrix
//the arguments are those of davidson() with these differences:
//blocksize: maximum number of vectors added to the subspace in one iteration (default 0 = nroots)
//eps: threshold for the NORM OF THE RESIDUAL A x - lambda x of each root (not for the last expansion coefficient as in davidson)
//maxit: maximum number of iterations, each of them needs up to blocksize products of the matrix with a vector
//maxkrylov: when it is reached, the method restarts from the Ritz vectors of the lowest nroots+blocksize roots; several roots are no problem
//initguess: as in davidson, or a function, functor or lambda taking (NRVec<T> &v, int i), called for each of the max(nroots,blocksize)
//start vectors; the remaining start vectors, and replacements of linearly dependent ones, are unit vectors at the lowest
//diagonal elements (at the ones closest to the target)
//target: the roots are chosen and ordered by |(A-target) x| instead of |lambda-target| (see the comment in the code)
//the matrix class needs what davidson needs; if it has also the block gemv (see block_gemv above), it is used automatically
//with incore=false still 2*max(nroots,blocksize)+2 vectors are kept in memory
//kramers: optional function, functor or lambda taking (NRVec<T> &v) which replaces v by K v, for a hermitean matrix A with a symmetry
//operator K which is antiunitary (antilinear, <K a,K b> = <b,a>; for real T linear and orthogonal), K^2 = -1 and K A = A K
//(time reversal of a system with an odd number of electrons). Every eigenvalue is then at least doubly degenerate, with the
//orthogonal eigenvectors x, K x (Kramers doublet), and <v,K v> = 0 for any v. The method adds every new vector v to the subspace
//together with K v, whose product with the matrix is K A v, so that it is a block method with the blocks (v, K v) at the cost of
//one product per block, and the subspace stays invariant to K. Then:
//	nroots, eivals, eivecs: DOUBLETS, each eigenvalue once with one eigenvector x; its partner is K x
//	blocksize: products (pairs of vectors) per iteration; maxkrylov is still the number of vectors in the subspace, i.e. two per product
//	K^2 = -1 and <x,K x> = 0 are checked on the first start vector, the commutation with the matrix is NOT checked
template <typename T, typename Matrix, typename E, typename G=void (*)(NRVec<T> &), typename K=void (*)(NRVec<T> &)>
void block_davidson(const Matrix &bigmat, NRVec<E> &eivals, NRVec<T> *eivecs, const char *eivecsfile,
		int nroots=1,  const bool verbose=0, const double eps=LA_precision<typename LA_traits<T>::normtype>::eigensolver_eps(),
		const bool incore=1, int maxit=100, const int maxkrylov = 500,
		G initguess=NULL, const typename LA_traits<T>::normtype *target=NULL, const char trans='n', int blocksize=0,
		K kramers=NULL)
{
typedef typename LA_traits<T>::normtype normtype;
if(trans!='n' && trans!='N' && trans!='t' && trans!='T' && trans!='c' && trans!='C') laerror("illegal trans in block_davidson");
const bool sym=bigmat.issymmetric();
const bool haskr=hasguess(kramers);
const int np= haskr?2:1; //vectors added to the subspace per new vector
if(haskr && !sym) laerror("kramers in block_davidson needs a hermitean matrix");
const bool cplx = LA_traits<E>::is_complex() && !sym; //complex eigenvalues are possible and wanted
const bool pairs = !sym && !LA_traits<T>::is_complex(); //complex eigenvector of a real matrix as two real vectors
if(!sym && LA_traits<T>::is_complex() && !cplx) laerror("complex eivals needed for a non-hermitean complex matrix in block_davidson");
const int n=bigmat.nrows();
if ( n!= (int)bigmat.ncols()) laerror("non-square matrix in block_davidson");
if(eivals.size()<nroots) laerror("too small eivals dimension in block_davidson");
if(haskr && (n&1)) laerror("odd dimension of the matrix with kramers in block_davidson");
const int maxk=std::min(maxkrylov,n)/np*np; //maximum dimension of the subspace
if(nroots<1 || nroots>maxk/np) laerror("illegal number of roots in block_davidson");
if(blocksize<=0) blocksize=nroots;
if(blocksize>maxk/np) blocksize=maxk/np;
const int nstart=std::max(nroots,blocksize); //number of start vectors
const int nkeep=np*std::max(nroots,std::min(nroots+blocksize,maxk/np-blocksize)); //dimension of the subspace after a restart

krylovvectors<T> v(maxk,incore),av(maxk,incore); //orthonormal basis of the subspace and its products with the matrix
NRVec<NRVec<T> > x(np*(nstart+1)),y(np*(nstart+1)),kx(haskr?nstart+1:0); //new vectors and their products; Kramers partners of the new vectors
NRVec<T> vec1,vec2(n);
NRMat<T> smallH(maxk,maxk),smallV,smallM;
if(target) {smallM.resize(maxk,maxk); smallM=0;} //(Av_i,Av_j), for the residual norms of all Ritz vectors
NRVec<normtype> r(maxk),ri(maxk);
ri=0;
NRVec<int> root(nstart+1); //root to which x[i] belongs
NRVec<int> stamp(maxk); //generation of the subspace in which the root was found converged, -1 if not converged
stamp= -1;
smallH=0;

block_startvectors(bigmat,x,nstart,initguess,target,vec2,kramers);
if(haskr)
	{
	vec1=x[0];
	callkramers(kramers,vec1);
	const normtype t=std::abs(x[0]*vec1);
	callkramers(kramers,vec1);
	vec1+=x[0];
	if(t>100*std::numeric_limits<normtype>::epsilon() || vec1.norm()>100*std::numeric_limits<normtype>::epsilon())
		laerror("kramers in block_davidson is not an antiunitary operator with K^2 = -1");
	}

int k=0; //dimension of the subspace
int nc=nstart; //number of new vectors in x
int gen=0; //generation of the subspace, incremented when it is extended
int nr=nroots; //number of roots which have to converge
bool plain=false; //the residuals themselves are the new vectors
int it;
for(it=0; it<=maxit; ++it)
{
//orthonormalize the new vectors to the subspace and to each other, linearly dependent ones are dropped
nc=block_orthonormalize(v,k,x,nc,vec2,kramers,&kx);
if(nc==0)
	{
	//the preconditioned corrections lie in the subspace: take the residuals themselves, which are orthogonal to it
	if(!plain) {plain=true; goto residuals;}
	std::cout<<"Block Davidson: warning: all correction vectors vanished in the orthogonalization\n";
	std::cout.flush();
	goto converged;
	}
plain=false;

//products with the matrix
{
const bool blockproduct=block_gemv(bigmat,&y[0],trans,&x[0],nc,0);
if(verbose && it==0) {std::cout <<"Block Davidson: "<<(blockproduct?"block gemv of the matrix class":"repeated gemv")<<" is used\n"; std::cout.flush();}
}
if(haskr) //every new vector is followed by its Kramers partner, whose product with the matrix is the partner of the product
	{
	for(int i=nc-1; i>=0; --i)
		{
		x[2*i]=x[i];
		x[2*i+1]=kx[i];
		y[2*i]=y[i];
		y[2*i+1]=y[i];
		callkramers(kramers,y[2*i+1]);
		}
	nc*=2;
	}

//extend the subspace and its matrix
for(int j=0; j<k; ++j)
	{
	const NRVec<T> &vj=v.get(j,vec2);
	for(int i=0; i<nc; ++i)
		{
		smallH(j,k+i) = vj*y[i];
		if(sym) smallH(k+i,j) = LA_traits<T>::conjugate(smallH(j,k+i));
		}
	}
for(int i=0; i<nc; ++i) for(int l=0; l<(sym?i+1:nc); ++l)
	{
	smallH(k+l,k+i) = x[l]*y[i];
	if(sym) smallH(k+i,k+l) = LA_traits<T>::conjugate(smallH(k+l,k+i));
	}
if(!sym||target) //the stored products are needed for the lower part of a non-hermitean matrix and for the matrix of A^2
	{
	for(int j=0; j<k; ++j)
		{
		const NRVec<T> &avj=av.get(j,vec2);
		for(int i=0; i<nc; ++i)
			{
			if(!sym) smallH(k+i,j) = x[i]*avj;
			if(target)
				{
				smallM(j,k+i) = avj*y[i];
				smallM(k+i,j) = LA_traits<T>::conjugate(smallM(j,k+i));
				}
			}
		}
	if(target) for(int i=0; i<nc; ++i) for(int l=0; l<=i; ++l)
		{
		smallM(k+l,k+i) = y[l]*y[i];
		smallM(k+i,k+l) = LA_traits<T>::conjugate(smallM(k+l,k+i));
		}
	}
for(int i=0; i<nc; ++i)
	{
	v.put(x[i],k+i);
	av.put(y[i],k+i);
	}
k+=nc;
++gen;

smallV=smallH;
if(sym) diagonalize(smallV,r,1,1,k); //ascending order
else
	{
	NRMat<T> scratch=smallV;
	gdiagonalize(scratch,r,ri,(NRMat<T> *)NULL,&smallV,1,k); //unsorted, normalized eigenvectors in columns, a complex pair of a real matrix in two columns
	}
if(target||!sym)
	{
	//Ordering of the eigenpairs. Non-hermitean matrix: by the real part, the two columns of a complex pair of a real matrix stay together.
	//With a target: by |(A-target) x|^2 = (lambda-target)^2 + |A x - lambda x|^2 (the equality holds for a hermitean matrix)
	//rather than by |lambda-target|: Ritz values inside the spectrum can be spurious (far from any eigenvalue, with a large residual)
	//and would be chosen instead of eigenvalues; |A x|^2 of all Ritz vectors comes cheaply from the subspace matrix of A^2, accurately enough for this purpose
	NRMat<T> mc;
	if(target) mc=smallM.submatrix(0,k-1,0,k-1)*smallV.submatrix(0,k-1,0,k-1);
	const NRMat<T> &c=smallV;
	NRVec<normtype> key(k);
	NRVec<int> first(k);
	int nkey=0;
	for(int i=0; i<k; ++i)
		{
		const bool pair= pairs && ri[i]!=0; //complex pair in the columns i,i+1
		first[nkey]=i;
		if(target)
			{
			T t=0;
			for(int l=i; l<=i+(pair?1:0); ++l) for(int j=0; j<k; ++j) t+= LA_traits<T>::conjugate(c(j,l))*mc(j,l);
			key[nkey] = LA_traits<T>::realpart(t) - 2* *target*r[i] + *target * *target;
			}
		else key[nkey]=r[i];
		++nkey;
		if(pair) ++i;
		}
	key.resize(nkey,true);
	NRPerm<int> p(nkey);
	key.sort(0,p);

	NRVec<normtype> rp(maxk),rip(maxk);
	rip=0; //elements beyond the present dimension are used later for a symmetric matrix, where ri is not recomputed
	NRMat<T> smallVp(maxk,maxk);
	int m=0;
	for(int i=0; i<nkey; ++i)
		{
		int l=first[p[i+1]-1];
		for(int np= (pairs && ri[l]!=0)?2:1; np>0; --np,++l,++m)
			{
			rp[m]= r[l];
			rip[m]= ri[l];
			for(int j=0; j<k; ++j) smallVp(j,m) = c(j,l);
			}
		}
	r = rp;
	ri = rip;
	smallV = smallVp;
	}
if(haskr)
	{
	//One Ritz vector of each Kramers doublet. The subspace matrix commutes with K, which in the basis (v_i, K v_i) maps the
	//coefficients (c_2i, c_2i+1) to (-conj(c_2i+1), conj(c_2i)), so that its eigenvalues are pairwise equal and the
	//eigenvectors of a doublet are arbitrarily mixed (also those of several doublets which are degenerate). The columns are
	//taken in their order, and a column is kept if it does not lie in the span of the kept ones and their partners;
	//the threshold is small enough that no doublet is lost whatever basis of a degenerate level the diagonalization returned
	const int nsel=std::min(k,nkeep)/2;
	const normtype thr=std::sqrt(std::sqrt(std::numeric_limits<normtype>::epsilon()));
	NRMat<T> sel(k,nsel);
	NRVec<normtype> rsel(nsel);
	NRVec<T> c(k);
	int m=0;
	for(int col=0; col<k && m<nsel; ++col)
		{
		for(int j=0; j<k; ++j) c[j]=smallV(j,col);
		for(int pass=0; pass<2; ++pass) for(int l=0; l<m; ++l)
			{
			T a=0,b=0; //components along the kept vector and along its partner
			for(int j=0; j<k; j+=2)
				{
				a+= LA_traits<T>::conjugate(sel(j,l))*c[j] + LA_traits<T>::conjugate(sel(j+1,l))*c[j+1];
				b+= sel(j,l)*c[j+1] - sel(j+1,l)*c[j];
				}
			for(int j=0; j<k; j+=2)
				{
				c[j] -= a*sel(j,l) - b*LA_traits<T>::conjugate(sel(j+1,l));
				c[j+1] -= a*sel(j+1,l) + b*LA_traits<T>::conjugate(sel(j,l));
				}
			}
		const normtype t=c.norm();
		if(t<thr) continue;
		for(int j=0; j<k; ++j) sel(j,m)=c[j]/t;
		rsel[m++]=r[col];
		}
	if(m<nsel) laerror("Kramers doublets not found in block_davidson (does kramers commute with the matrix?)");
	for(int l=0; l<nsel; ++l)
		{
		r[l]=rsel[l];
		for(int j=0; j<k; ++j) smallV(j,l)=sel(j,l);
		}
	}
nr=nroots;
if(pairs)
	{
	if(cplx) {if(nroots<k && ri[nroots-1]>0) ++nr;} //one more if nroots cuts a complex pair
	else //real eivals: all roots up to the nroots-th real one
		{
		int nreal=0;
		for(nr=0; nr<k && nreal<nroots; ++nr) if(ri[nr]==0) ++nreal;
		}
	}

//residual vectors A x - lambda x of up to blocksize roots: of the lowest ones which are not converged, and when there are none,
//of those which converged in a smaller subspace and have to be verified in the present one
residuals:
for(;;)
	{
	nc=0;
	for(int i=0; i<nr && nc<blocksize; ++i) if(stamp[i]<0) root[nc++]=i;
	if(nc==0) for(int i=0; i<nr && nc<blocksize; ++i) if(stamp[i]!=gen) root[nc++]=i;
	if(nc==0) goto converged;
	if(pairs && ri[root[nc-1]]>0 && root[nc-1]+1<k) {root[nc]=root[nc-1]+1; ++nc;} //both vectors of a complex pair, one residual alone does not converge it
	for(int a=0; a<nc; ++a)
		{
		x[a].resize(n); //detaches from the stored vector
		x[a].clear();
		}
	for(int j=0; j<k; ++j)
		{
		{
		const NRVec<T> &vj=v.get(j,vec2);
		for(int a=0; a<nc; ++a)
			{
			const int i=root[a];
			T eival=r[i];
			LA_traits<T>::setimagpart(eival,ri[i]); //does nothing for real T
			x[a].axpy(-eival*smallV(j,i),vj);
			if(pairs && ri[i]!=0) x[a].axpy(ri[i]*smallV(j,ri[i]>0?i+1:i-1),vj); //A u - a u + b v or A v - a v - b u
			}
		}
		const NRVec<T> &avj=av.get(j,vec2);
		for(int a=0; a<nc; ++a) x[a].axpy(smallV(j,root[a]),avj);
		}
	int m=0;
	for(int a=0; a<nc; ++a)
		{
		const normtype t=x[a].norm();
		if(verbose)
			{
			std::cout <<"Block Davidson: iter="<<it <<" dim="<<k<<" root="<<root[a]<<" eigenvalue="<<r[root[a]];
			if(!sym) std::cout <<" imag="<<ri[root[a]];
			std::cout <<" residual="<<t<<"\n";
			}
		if(t<eps) stamp[root[a]]=gen;
		else
			{
			stamp[root[a]]= -1;
			if(a>m) x[m].swap(x[a]);
			root[m++]=root[a];
			}
		}
	if(verbose) std::cout.flush();
	nc=m;
	if(nc) break;
	}

int kk=std::max(nkeep,nr); //dimension of the subspace after a restart
if(pairs && kk<k && ri[kk-1]>0) ++kk; //do not cut a complex pair
if(k+np*nc>maxk && k>kk && k<n) //restart from the Ritz vectors of the lowest roots (the residuals stay valid)
	{
	NRMat<T> q=smallV.submatrix(0,k-1,0,kk-1);
	if(haskr) for(int l=kk/2-1; l>=0; --l) for(int j=0; j<k; j+=2) //the kept vector of each doublet followed by its partner
		{
		const T c0=smallV(j,l), c1=smallV(j+1,l);
		q(j,2*l)=c0;
		q(j+1,2*l)=c1;
		q(j,2*l+1)= -LA_traits<T>::conjugate(c1);
		q(j+1,2*l+1)=LA_traits<T>::conjugate(c0);
		}
	int nq=kk;
	if(!sym) nq=subspace_orthonormalize(q,k); //the Ritz vectors are not orthogonal: orthonormal basis of their space
	const NRMat<T> qh=q.transpose(true);
	const NRMat<T> hnew=qh*(smallH.submatrix(0,k-1,0,k-1)*q);
	const NRMat<T> cnew=qh*smallV.submatrix(0,k-1,0,k-1); //the Ritz vectors in the new basis
	v.transform(q,k,nq,vec1,vec2);
	av.transform(q,k,nq,vec1,vec2);
	smallH=0;
	smallH.storesubmatrix(0,0,hnew);
	if(target)
		{
		const NRMat<T> mnew=qh*(smallM.submatrix(0,k-1,0,k-1)*q);
		smallM=0;
		smallM.storesubmatrix(0,0,mnew);
		}
	smallV=cnew;
	k=nq;
	if(verbose) {std::cout <<"Block Davidson: restart with dim="<<k<<"\n"; std::cout.flush();}
	}
if(k+np*nc>maxk) nc=(maxk-k)/np;
if(nc==0)
	{
	if(k<n) laerror("maxkrylov too small in block_davidson");
	std::cout<<"Block Davidson: warning: the subspace is the whole space and the residuals are not below eps\n";
	std::cout.flush();
	goto converged;
	}

//correction vectors by the diagonal preconditioner
if(!plain)
{
const T *diagonal = bigmat.diagonalof(vec2,false,true);
for(int a=0; a<nc; ++a)
	{
	NRVec<T> &xa=x[a];
	xa.copyonwrite();
	const normtype eival=r[root[a]];
	for(int i=0; i<n; ++i)
		{
		normtype denom = LA_traits<T>::realpart(diagonal[i]) - eival;
		denom = denom<0?-std::max((normtype)0.1,std::abs(denom)):std::max((normtype)0.1,std::abs(denom));
		xa[i] /= denom;
		}
	}
}
}
laerror("no convergence in block_davidson");

converged:
if(verbose) {std::cout << "Block Davidson converged in "<<it<<" iterations.\n"; std::cout.flush();}
AuxStorage<typename LA_traits<T>::elementtype> *ev=NULL;
if(eivecsfile) ev = new AuxStorage<typename LA_traits<T>::elementtype>(eivecsfile);
vec1.resize(n);
{
int m=0;
for(int i=0; i<k && m<nroots; ++i)
	{
	if(pairs && !cplx && ri[i]!=0) continue; //complex pairs are not returned in a real eivals
	eivals[m]=r[i];
	LA_traits<E>::setimagpart(eivals[m],ri[i]); //does nothing for real E
	if(eivecs || eivecsfile)
		{
		vec1.clear();
		for(int j=0; j<k; ++j) vec1.axpy(smallV(j,i),v.get(j,vec2));
		if(pairs && ri[i]!=0) //both real vectors of a complex eigenvector get the same factor
			{
			const int p= ri[i]>0?i:i-1;
			normtype t=0;
			for(int j=0; j<k; ++j) t+= LA_traits<T>::sqrabs(smallV(j,p))+LA_traits<T>::sqrabs(smallV(j,p+1));
			vec1 *= 1/std::sqrt(t);
			}
		else vec1.normalize();
		if(eivecs) eivecs[m]|=vec1;
		if(eivecsfile) ev->put(vec1,m);
		}
	++m;
	}
if(m<nroots) {if(eivecsfile) delete ev; laerror("fewer real eigenvalues than nroots found in block_davidson");}
}
if(eivecsfile) delete ev;
} //block_davidson


//Two-sided block Davidson method: left and right eigenvectors of a non-symmetric (non-hermitean) matrix in one iteration
//(normally called through lr_block_davidson() below, which first tries two separate runs of block_davidson())
//The arguments are those of block_davidson() with lefteivecs added after eivecs; with lefteivecs==NULL block_davidson() is called.
//ONE orthonormal basis U is kept for both kinds of vectors, with the products A U and A^+ U. The right Ritz vectors x = U s and the
//left ones y = U t are the right and left eigenvectors of the same subspace matrix U^+ A U for the same Ritz value, so that they
//are paired by construction, and the projection is orthogonal as in block_davidson (no spurious Ritz values; two separate bases
//for the left and right vectors with the pencil (W^+ A V, W^+ V) were tried and rejected for this reason, see the manual).
//Each unconverged root gives up to two new vectors per iteration, its right and its left correction, and each new vector needs
//a product with A and one with A^+ (gemv with 't' for a real and 'c' for a complex matrix; with trans='c' or 't' the roles are
//exchanged): up to 4*blocksize products per iteration.
//A root is converged when both residual norms |A x - lambda x| and |A^+ y - conj(lambda) y|, for x and y of norm 1, are below eps.
//
//NORMALIZATION of the returned vectors: the right eigenvectors have the norm 1 as in block_davidson (the two real vectors u,v
//of a complex pair of a real matrix |u|^2+|v|^2=1), and the left ones are scaled and, inside (nearly) degenerate sets, combined
//so that the returned vectors are biorthonormal: lefteivecs[i]^+ eivecs[j] = delta_ij. For a real matrix this holds for the
//REAL vectors, also for the two vectors of a complex pair: with x=u+iv in eivecs[i],eivecs[i+1] and y=yu+iyv in
//lefteivecs[i],lefteivecs[i+1] (y^+ A = lambda y^+ for the eigenvalue lambda=a+ib of eivals[i]) it is yu.u=yv.v=1, yu.v=yv.u=0,
//i.e. y^+ x = 2 for the complex vectors. If nroots cuts a pair, only u and yu are returned, with yu.u=1.
//With a real eivals only the real eigenvalues are returned, as in block_davidson.
//eivecsfile receives the right eigenvectors. A symmetric (hermitean) matrix is passed to block_davidson and the vectors are copied.
//Besides the three stored sets, 6*max(nroots,blocksize)+2 vectors are kept in memory.
template <typename T, typename Matrix, typename E, typename G=void (*)(NRVec<T> &)>
void twosided_block_davidson(const Matrix &bigmat, NRVec<E> &eivals, NRVec<T> *eivecs, NRVec<T> *lefteivecs, const char *eivecsfile,
		int nroots=1,  const bool verbose=0, const double eps=LA_precision<typename LA_traits<T>::normtype>::eigensolver_eps(),
		const bool incore=1, int maxit=100, const int maxkrylov = 500,
		G initguess=NULL, const typename LA_traits<T>::normtype *target=NULL, const char trans='n', int blocksize=0)
{
typedef typename LA_traits<T>::normtype normtype;
if(!lefteivecs)
	{
	block_davidson(bigmat,eivals,eivecs,eivecsfile,nroots,verbose,eps,incore,maxit,maxkrylov,initguess,target,trans,blocksize);
	return;
	}
if(trans!='n' && trans!='N' && trans!='t' && trans!='T' && trans!='c' && trans!='C') laerror("illegal trans in twosided_block_davidson");
if(bigmat.issymmetric()) //the left eigenvectors are the right ones
	{
	block_davidson(bigmat,eivals,lefteivecs,eivecsfile,nroots,verbose,eps,incore,maxit,maxkrylov,initguess,target,trans,blocksize);
	if(eivecs) for(int i=0; i<nroots; ++i) eivecs[i]|=lefteivecs[i];
	return;
	}
const bool cplx = LA_traits<E>::is_complex(); //complex eigenvalues are wanted
const bool pairs = !LA_traits<T>::is_complex(); //complex eigenvector of a real matrix as two real vectors
if(!pairs && !cplx) laerror("complex eivals needed for a non-hermitean complex matrix in twosided_block_davidson");
if(!pairs && (trans=='t'||trans=='T')) laerror("trans 't' is not possible for a complex matrix in twosided_block_davidson");
const char transl= (trans=='n'||trans=='N') ? (pairs?'t':'c') : 'n'; //for the products with the hermitean conjugate of op(A)
const int n=bigmat.nrows();
if ( n!= (int)bigmat.ncols()) laerror("non-square matrix in twosided_block_davidson");
if(eivals.size()<nroots) laerror("too small eivals dimension in twosided_block_davidson");
const int maxk=std::min(maxkrylov,n); //maximum dimension of the subspace
if(nroots<1 || nroots>maxk) laerror("illegal number of roots in twosided_block_davidson");
if(blocksize<=0) blocksize=nroots;
if(blocksize>maxk) blocksize=maxk;
const int nstart=std::max(nroots,blocksize); //number of start vectors
const int nkeep=std::max(nroots,std::min(nroots+blocksize,maxk/2-blocksize)); //number of roots whose Ritz vectors are kept at a restart

krylovvectors<T> u(maxk,incore),au(maxk,incore),atu(maxk,incore); //orthonormal basis, its products with A and with A^+
NRVec<NRVec<T> > x(2*nstart+2),y(2*nstart+2),yt(2*nstart+2); //new vectors and their two products
NRVec<T> vec1,vec2(n);
NRMat<T> smallH(maxk,maxk),smallVR,smallVL,smallM;
if(target) {smallM.resize(maxk,maxk); smallM=0;} //(Au_i,Au_j), for the residual norms of all right Ritz vectors
NRVec<normtype> r(maxk),ri(maxk),shift(2*nstart+2);
ri=0;
NRVec<int> root(nstart+1); //the roots whose residuals are being computed
NRVec<int> stamp(maxk); //generation of the subspace in which the root was found converged, -1 if not converged
stamp= -1;
smallH=0;

block_startvectors(bigmat,x,nstart,initguess,target,vec2);

int k=0; //dimension of the subspace
int nc=nstart; //number of new vectors in x
int gen=0; //generation of the subspace, incremented when it is extended
int nr=nroots; //number of roots which have to converge
bool plain=false; //the residuals themselves are the new vectors
int it;
for(it=0; it<=maxit; ++it)
{
//orthonormalize the new vectors to the subspace and to each other, linearly dependent ones are dropped
nc=block_orthonormalize(u,k,x,nc,vec2);
if(nc==0)
	{
	//the preconditioned corrections lie in the subspace: take the residuals themselves
	if(!plain) {plain=true; goto residuals;}
	std::cout<<"LR block Davidson: warning: all correction vectors vanished in the orthogonalization\n";
	std::cout.flush();
	goto converged;
	}
plain=false;

//products with the matrix and with its hermitean conjugate
{
const bool blockproduct=block_gemv(bigmat,&y[0],trans,&x[0],nc,0);
block_gemv(bigmat,&yt[0],transl,&x[0],nc,0);
if(verbose && it==0) {std::cout <<"LR block Davidson: "<<(blockproduct?"block gemv of the matrix class":"repeated gemv")<<" is used\n"; std::cout.flush();}
}

//extend the subspace and its matrix H = U^+ A U
for(int j=0; j<k; ++j)
	{
	const NRVec<T> &uj=u.get(j,vec2);
	for(int i=0; i<nc; ++i)
		{
		smallH(j,k+i) = uj*y[i];
		smallH(k+i,j) = yt[i]*uj; //(A^+ x_i)^+ u_j
		}
	}
for(int i=0; i<nc; ++i) for(int l=0; l<nc; ++l) smallH(k+l,k+i) = x[l]*y[i];
if(target)
	{
	for(int j=0; j<k; ++j)
		{
		const NRVec<T> &auj=au.get(j,vec2);
		for(int i=0; i<nc; ++i)
			{
			smallM(j,k+i) = auj*y[i];
			smallM(k+i,j) = LA_traits<T>::conjugate(smallM(j,k+i));
			}
		}
	for(int i=0; i<nc; ++i) for(int l=0; l<=i; ++l)
		{
		smallM(k+l,k+i) = y[l]*y[i];
		smallM(k+i,k+l) = LA_traits<T>::conjugate(smallM(k+l,k+i));
		}
	}
for(int i=0; i<nc; ++i)
	{
	u.put(x[i],k+i);
	au.put(y[i],k+i);
	atu.put(yt[i],k+i);
	}
k+=nc;
++gen;

//right and left eigenvectors of the subspace matrix: H s = lambda s, t^+ H = lambda t^+
{
NRMat<T> a=smallH;
smallVR=smallH;
smallVL=smallH;
gdiagonalize(a,r,ri,&smallVL,&smallVR,1,k); //unsorted, normalized, a complex pair of a real matrix in two columns
}
{
//ordering by the real part or with respect to the target (see block_davidson); the two columns of a complex pair stay together
NRMat<T> mc;
if(target) mc=smallM.submatrix(0,k-1,0,k-1)*smallVR.submatrix(0,k-1,0,k-1);
NRVec<normtype> key(k);
NRVec<int> first(k);
int nkey=0;
for(int i=0; i<k; ++i)
	{
	const bool pair= pairs && ri[i]!=0; //complex pair in the columns i,i+1
	first[nkey]=i;
	if(target)
		{
		T t=0;
		for(int l=i; l<=i+(pair?1:0); ++l) for(int j=0; j<k; ++j) t+= LA_traits<T>::conjugate(smallVR(j,l))*mc(j,l);
		key[nkey] = LA_traits<T>::realpart(t) - 2* *target*r[i] + *target * *target;
		}
	else key[nkey]=r[i];
	++nkey;
	if(pair) ++i;
	}
key.resize(nkey,true);
NRPerm<int> p(nkey);
key.sort(0,p);

NRVec<normtype> rp(maxk),rip(maxk);
rip=0;
NRMat<T> smallVRp(maxk,maxk),smallVLp(maxk,maxk);
int m=0;
for(int i=0; i<nkey; ++i)
	{
	int l=first[p[i+1]-1];
	for(int np= (pairs && ri[l]!=0)?2:1; np>0; --np,++l,++m)
		{
		rp[m]= r[l];
		rip[m]= ri[l];
		for(int j=0; j<k; ++j)
			{
			smallVRp(j,m) = smallVR(j,l);
			smallVLp(j,m) = smallVL(j,l);
			}
		}
	}
r = rp;
ri = rip;
smallVR = smallVRp;
smallVL = smallVLp;
}
nr=nroots;
if(pairs)
	{
	if(cplx) {if(nroots<k && ri[nroots-1]>0) ++nr;} //one more if nroots cuts a complex pair
	else //real eivals: all roots up to the nroots-th real one
		{
		int nreal=0;
		for(nr=0; nr<k && nreal<nroots; ++nr) if(ri[nr]==0) ++nreal;
		}
	}

//right and left residual vectors A x - lambda x and A^+ y - conj(lambda) y of up to blocksize roots: of the lowest ones which are
//not converged, and when there are none, of those which converged in a smaller subspace and have to be verified in the present one;
//the right residual of the root root[a] is made in x[2*a], the left one in x[2*a+1]
residuals:
for(;;)
	{
	int na=0;
	for(int i=0; i<nr && na<blocksize; ++i) if(stamp[i]<0) root[na++]=i;
	if(na==0) for(int i=0; i<nr && na<blocksize; ++i) if(stamp[i]!=gen) root[na++]=i;
	if(na==0) goto converged;
	if(pairs && ri[root[na-1]]>0 && root[na-1]+1<k) {root[na]=root[na-1]+1; ++na;} //both vectors of a complex pair, one residual alone does not converge it
	for(int a=0; a<2*na; ++a)
		{
		x[a].resize(n); //detaches from the stored vector
		x[a].clear();
		}
	for(int j=0; j<k; ++j)
		{
		{
		const NRVec<T> &uj=u.get(j,vec2);
		for(int a=0; a<na; ++a)
			{
			const int i=root[a];
			const int q= ri[i]>0?i+1:i-1; //the other vector of a complex pair
			T eival=r[i];
			LA_traits<T>::setimagpart(eival,ri[i]); //does nothing for real T
			x[2*a].axpy(-eival*smallVR(j,i),uj);
			if(pairs && ri[i]!=0) x[2*a].axpy(ri[i]*smallVR(j,q),uj); //A u - a u + b v or A v - a v - b u
			LA_traits<T>::setimagpart(eival,-ri[i]); //conjugated eigenvalue
			x[2*a+1].axpy(-eival*smallVL(j,i),uj);
			if(pairs && ri[i]!=0) x[2*a+1].axpy(-ri[i]*smallVL(j,q),uj); //A^T yu - a yu - b yv or A^T yv - a yv + b yu
			}
		}
		{
		const NRVec<T> &auj=au.get(j,vec2);
		for(int a=0; a<na; ++a) x[2*a].axpy(smallVR(j,root[a]),auj);
		}
		const NRVec<T> &atuj=atu.get(j,vec2);
		for(int a=0; a<na; ++a) x[2*a+1].axpy(smallVL(j,root[a]),atuj);
		}
	nc=0;
	for(int a=0; a<na; ++a)
		{
		const normtype tr=x[2*a].norm();
		const normtype tl=x[2*a+1].norm();
		if(verbose) std::cout <<"LR block Davidson: iter="<<it <<" dim="<<k<<" root="<<root[a]<<" eigenvalue="<<r[root[a]]<<" imag="<<ri[root[a]]<<" right residual="<<tr<<" left residual="<<tl<<"\n";
		if(tr<eps && tl<eps) stamp[root[a]]=gen;
		else
			{
			stamp[root[a]]= -1;
			//the residuals which are not below eps give the new vectors, they are moved to the beginning of x
			if(!(tr<eps)) {if(2*a>nc) x[nc].swap(x[2*a]); shift[nc]=r[root[a]]; ++nc;}
			if(!(tl<eps)) {if(2*a+1>nc) x[nc].swap(x[2*a+1]); shift[nc]=r[root[a]]; ++nc;}
			}
		}
	if(verbose) std::cout.flush();
	if(nc) break;
	}

if(k+nc>maxk && k<n) //restart from an orthonormal basis of the right and left Ritz vectors of the lowest roots (the residuals stay valid)
	{
	int kk=std::max(nkeep,nr);
	if(pairs && kk<k && ri[kk-1]>0) ++kk; //do not cut a complex pair
	if(kk>k) kk=k;
	NRMat<T> q(k,2*kk);
	for(int i=0; i<kk; ++i) for(int j=0; j<k; ++j)
		{
		q(j,i)=smallVR(j,i);
		q(j,kk+i)=smallVL(j,i);
		}
	const int nq=subspace_orthonormalize(q,k);
	if(nq<k)
		{
		const NRMat<T> qh=q.transpose(true);
		const NRMat<T> hnew=qh*(smallH.submatrix(0,k-1,0,k-1)*q);
		const NRMat<T> crnew=qh*smallVR.submatrix(0,k-1,0,k-1); //the Ritz vectors in the new basis
		const NRMat<T> clnew=qh*smallVL.submatrix(0,k-1,0,k-1);
		u.transform(q,k,nq,vec1,vec2);
		au.transform(q,k,nq,vec1,vec2);
		atu.transform(q,k,nq,vec1,vec2);
		smallH=0;
		smallH.storesubmatrix(0,0,hnew);
		if(target)
			{
			const NRMat<T> mnew=qh*(smallM.submatrix(0,k-1,0,k-1)*q);
			smallM=0;
			smallM.storesubmatrix(0,0,mnew);
			}
		smallVR=crnew;
		smallVL=clnew;
		k=nq;
		if(verbose) {std::cout <<"LR block Davidson: restart with dim="<<k<<"\n"; std::cout.flush();}
		}
	}
if(k+nc>maxk) nc=maxk-k;
if(nc==0)
	{
	if(k<n) laerror("maxkrylov too small in twosided_block_davidson");
	std::cout<<"LR block Davidson: warning: the subspace is the whole space and the residuals are not below eps\n";
	std::cout.flush();
	goto converged;
	}

//correction vectors by the diagonal preconditioner
if(!plain)
{
const T *diagonal = bigmat.diagonalof(vec2,false,true);
for(int a=0; a<nc; ++a)
	{
	NRVec<T> &xa=x[a];
	xa.copyonwrite();
	const normtype eival=shift[a]; //real part of the eigenvalue of the root to which the vector belongs
	for(int i=0; i<n; ++i)
		{
		normtype denom = LA_traits<T>::realpart(diagonal[i]) - eival;
		denom = denom<0?-std::max((normtype)0.1,std::abs(denom)):std::max((normtype)0.1,std::abs(denom));
		xa[i] /= denom;
		}
	}
}
}
laerror("no convergence in twosided_block_davidson");

converged:
if(verbose) {std::cout << "LR block Davidson converged in "<<it<<" iterations.\n"; std::cout.flush();}
{
//coefficients of the returned right and left eigenvectors in the basis; if nroots cuts a complex pair, its second
//vector takes part in the biorthonormalization too (the overlap of single real vectors of a pair depends on an arbitrary phase)
//the right vectors get the norm 1 (the two vectors of a complex pair together)
NRMat<T> cr(k,nroots+1),cl(k,nroots+1);
int m=0;
normtype f=1;
for(int i=0; i<k && m<nroots; ++i)
	{
	if(pairs && !cplx && ri[i]!=0) continue; //complex pairs are not returned in a real eivals
	eivals[m]=r[i];
	LA_traits<E>::setimagpart(eivals[m],ri[i]); //does nothing for real E
	const bool pair= pairs && ri[i]>0 && i+1<k; //the first vector of a complex pair
	if(!(pairs && ri[i]<0)) //the second vector of a pair has the factor of the first one
		{
		normtype t=0;
		for(int l=i; l<=i+(pair?1:0); ++l) for(int j=0; j<k; ++j) t+= LA_traits<T>::sqrabs(smallVR(j,l));
		f=1/std::sqrt(t);
		}
	const bool cut= pair && m==nroots-1;
	for(int l=0; l<(cut?2:1); ++l) for(int j=0; j<k; ++j)
		{
		cr(j,m+l)=f*smallVR(j,i+l);
		cl(j,m+l)=smallVL(j,i+l);
		}
	m+= cut?2:1;
	}
if(m<nroots) laerror("fewer real eigenvalues than nroots found in twosided_block_davidson");
if(m==nroots)
	{
	cr=cr.submatrix(0,k-1,0,nroots-1);
	cl=cl.submatrix(0,k-1,0,nroots-1);
	}
//the left vectors are made biorthonormal to the right ones: y_i^+ x_j = t_i^+ s_j
{
const NRMat<T> o=cl.transpose(true)*cr;
if(verbose) //|y^+ x| of the left and right eigenvectors of norm 1, the reciprocal of the condition number of the eigenvalue
	{
	for(int i=0; i<m; ++i)
		{
		normtype c=std::abs(o(i,i));
		const bool pair= pairs && cplx && i+1<m && LA_traits<E>::imagpart(eivals[i])>0;
		if(pair) c=std::sqrt(LA_traits<T>::sqrabs(o(i,i)+o(i+1,i+1))+LA_traits<T>::sqrabs(o(i,i+1)-o(i+1,i)));
		for(int l=i; l<=i+(pair?1:0); ++l) if(l<nroots) std::cout <<"LR block Davidson: root "<<l<<" overlap of the normalized left and right eigenvector "<<c<<"\n";
		if(pair) ++i;
		}
	std::cout.flush();
	}
cl=cl*calcinverse(o).transpose(true);
}
AuxStorage<typename LA_traits<T>::elementtype> *ev=NULL;
if(eivecsfile) ev = new AuxStorage<typename LA_traits<T>::elementtype>(eivecsfile);
vec1.resize(n);
for(int i=0; i<nroots; ++i)
	{
	if(eivecs || eivecsfile)
		{
		vec1.clear();
		for(int j=0; j<k; ++j) vec1.axpy(cr(j,i),u.get(j,vec2));
		if(eivecs) eivecs[i]|=vec1;
		if(eivecsfile) ev->put(vec1,i);
		}
	vec1.clear();
	for(int j=0; j<k; ++j) vec1.axpy(cl(j,i),u.get(j,vec2));
	lefteivecs[i]|=vec1;
	}
if(eivecsfile) delete ev;
}
} //twosided_block_davidson


//Left and right eigenvectors of a non-symmetric (non-hermitean) matrix, paired and biorthonormal
//The arguments are those of block_davidson() with lefteivecs added after eivecs and twosided at the end;
//with lefteivecs==NULL block_davidson() is called.
//Normally two separate runs of block_davidson() are made, for the right and (by trans) for the left eigenvectors, which needs
//fewer products than the two-sided iteration. Then the left vectors are replaced by the dual basis of the right ones in their span,
//so that lefteivecs[i]^+ eivecs[j] = delta_ij (the NORMALIZATION described at twosided_block_davidson() above); this defines
//the pairing without any comparison of eigenvalues. The eigenvalues are recomputed as the two-sided Rayleigh quotients y^+ A x
//(one more product per root). This is right only if both runs found the same roots; if the overlap matrix of the two sets
//of vectors shows that they did not, or if nroots cuts a complex pair, twosided_block_davidson() is called (with a warning).
//twosided=true calls twosided_block_davidson() at once.
template <typename T, typename Matrix, typename E, typename G=void (*)(NRVec<T> &)>
void lr_block_davidson(const Matrix &bigmat, NRVec<E> &eivals, NRVec<T> *eivecs, NRVec<T> *lefteivecs, const char *eivecsfile,
		int nroots=1,  const bool verbose=0, const double eps=LA_precision<typename LA_traits<T>::normtype>::eigensolver_eps(),
		const bool incore=1, int maxit=100, const int maxkrylov = 500,
		G initguess=NULL, const typename LA_traits<T>::normtype *target=NULL, const char trans='n', int blocksize=0, const bool twosided=false)
{
typedef typename LA_traits<T>::normtype normtype;
if(!lefteivecs)
	{
	block_davidson(bigmat,eivals,eivecs,eivecsfile,nroots,verbose,eps,incore,maxit,maxkrylov,initguess,target,trans,blocksize);
	return;
	}
if(twosided || bigmat.issymmetric())
	{
	twosided_block_davidson(bigmat,eivals,eivecs,lefteivecs,eivecsfile,nroots,verbose,eps,incore,maxit,maxkrylov,initguess,target,trans,blocksize);
	return;
	}
const bool pairs = !LA_traits<T>::is_complex(); //complex eigenvector of a real matrix as two real vectors
if(!pairs && (trans=='t'||trans=='T')) laerror("trans 't' is not possible for a complex matrix in lr_block_davidson");
const char transl= (trans=='n'||trans=='N') ? (pairs?'t':'c') : 'n'; //hermitean conjugate of op(A)
NRVec<NRVec<T> > x(nroots),y(nroots); //right and left eigenvectors of the separate runs
NRVec<E> eleft(eivals.size());
NRMat<T> o(nroots,nroots);

block_davidson(bigmat,eivals,&x[0],eivecsfile,nroots,verbose,eps,incore,maxit,maxkrylov,initguess,target,trans,blocksize);
bool ok= !(pairs && LA_traits<E>::imagpart(eivals[nroots-1])>0); //nroots must not cut a complex pair
if(ok)
	{
	block_davidson(bigmat,eleft,&y[0],(const char *)NULL,nroots,verbose,eps,incore,maxit,maxkrylov,initguess,target,transl,blocksize);
	//overlap matrix of the left and right vectors: nearly singular if the two runs did not find the same roots
	for(int i=0; i<nroots; ++i) for(int j=0; j<nroots; ++j) o(i,j)=y[i]*x[j];
	NRMat<T> tmp(o),u(nroots,nroots),vt(nroots,nroots);
	NRVec<normtype> sv(nroots);
	singular_decomposition(tmp,&u,sv,&vt);
	if(verbose) {std::cout <<"lr_block_davidson: singular values of the overlap matrix of the left and right vectors from "<<sv[nroots-1]<<" to "<<sv[0]<<"\n"; std::cout.flush();}
	ok= sv[nroots-1]>std::sqrt(eps)*sv[0];
	}
if(!ok)
	{
	std::cout <<"lr_block_davidson: warning: the separate runs for the left and right eigenvectors cannot be paired, the two-sided method is used\n";
	std::cout.flush();
	//started from the right eigenvectors, which are already known
	twosided_block_davidson(bigmat,eivals,eivecs,lefteivecs,eivecsfile,nroots,verbose,eps,incore,maxit,maxkrylov,
		[&](NRVec<T> &v, int i){if(i<nroots) v|=x[i]; else v.randomize(1.);},target,trans,blocksize);
	return;
	}

//dual basis: lefteivecs[i] = sum_k conj(o^{-1}(i,k)) y[k], so that lefteivecs[i]^+ x[j] = delta_ij
const NRMat<T> oi=calcinverse(o);
NRVec<T> vec(bigmat.nrows()),vec2;
for(int i=0; i<nroots; ++i)
	{
	vec.clear();
	for(int k=0; k<nroots; ++k) vec.axpy(LA_traits<T>::conjugate(oi(i,k)),y[k]);
	lefteivecs[i]|=vec;
	}
//eigenvalues as two-sided Rayleigh quotients; for a complex pair of a real matrix from the 2x2 block of y^+ A x
for(int i=0; i<nroots; ++i)
	{
	bigmat.gemv((T)0,vec,trans,(T)1,x[i]);
	if(pairs && LA_traits<E>::imagpart(eivals[i])>0)
		{
		vec2.resize(bigmat.nrows());
		bigmat.gemv((T)0,vec2,trans,(T)1,x[i+1]);
		eivals[i]=(lefteivecs[i]*vec+lefteivecs[i+1]*vec2)*(normtype)0.5;
		LA_traits<E>::setimagpart(eivals[i],LA_traits<T>::realpart(lefteivecs[i]*vec2-lefteivecs[i+1]*vec)*(normtype)0.5);
		eivals[i+1]=LA_traits<E>::conjugate(eivals[i]);
		++i;
		}
	else eivals[i]=lefteivecs[i]*vec;
	}
if(eivecs) for(int i=0; i<nroots; ++i) eivecs[i]=x[i];
} //lr_block_davidson


//reconstruction of explicit dense matrix from the implicit one (useful for debugging)
template <typename T, typename Matrix>
NRMat<T> explicit_matrix(const Matrix &bigmat) 
{
NRMat<T> r(bigmat.nrows(), bigmat.ncols());
for(int i=0; i<bigmat.ncols(); ++i)
        {
	NRVec<T> ket(bigmat.ncols());
        ket.clear();
        ket[i]=(T)1;
        NRVec<T> hket(bigmat.nrows());
        bigmat.gemv((T)0,hket,'n',(T)1,ket);
	for(int l=0; l<bigmat.nrows(); ++l) r(l,i) = hket[l];
        }

return r;
}

}//namespace
#endif
