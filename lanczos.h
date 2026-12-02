/*
    LA: linear algebra C++ interface library
    Copyright (C) 2025 Jiri Pittner <jiri.pittner@jh-inst.cas.cz> or <jiri@pittnerovi.com>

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
#ifndef _lanczos_h
#define _lanczos_h
#include "vec.h"
#include "smat.h"
#include "mat.h"
#include "sparsemat.h"
#include "nonclass.h"
#include "auxstorage.h"
#include "davidson.h"

//lanczos() has no restart and starts from one vector; block_lanczos() below restarts and starts from a block of vectors
//(with blocksize=1 it is the method of lanczos() with ghosts=2)

namespace LA {

//Lanczos diagonalization of hermitean matrix 
//matrix can be any class which has nrows(), ncols(), diagonalof(), issymmetric(), and gemv() available
//does not even have to be explicitly stored - direct CI
//therefore the whole implementation must be a template in a header
//the eigenvalues are real, eivals can be a real or complex vector (type E); trans ('n','t','c') is passed to gemv(),
//for a hermitean matrix 't' yields the complex conjugated eigenvectors (both as in davidson, to keep the argument lists compatible)
//ghosts: treatment of the spurious copies of converged eigenvalues due to the loss of orthogonality of the Lanczos vectors:
//0 none (plain Lanczos), 1 numerically multiple eigenvalues of the tridiagonal matrix are kept once (cheap),
//2 full reorthogonalization of each new vector to all previous ones (one dot and one axpy per stored vector and iteration)



template <typename T, typename Matrix, typename E>
extern void lanczos(const Matrix &bigmat, NRVec<E> &eivals, NRVec<T> *eivecs, const char *eivecsfile, 
		int nroots=1,  const bool verbose=0, const double eps=LA_precision<typename LA_traits<T>::normtype>::eigensolver_eps(),
	 	const bool incore=1, int maxit=100, const int maxkrylov = 1000,
		void (*initguess)(NRVec<T> &)=NULL, const typename LA_traits<T>::normtype *target=NULL, const char trans='n', const int ghosts=1)
{
if(!bigmat.issymmetric()) laerror("lanczos only for hermitean matrices");
if(trans!='n' && trans!='N' && trans!='t' && trans!='T' && trans!='c' && trans!='C') laerror("illegal trans in lanczos");
bool flag=0;
int n=bigmat.nrows();
if ( n!= (int)bigmat.ncols()) laerror("non-square matrix in lanczos");
if(eivals.size()<nroots) laerror("too small eivals dimension in lanczos");

NRVec<T> vec1(n),vec2(n);
NRVec<T> *v0;
AuxStorage<T> *s0,*s1;

if(incore)
	{
	v0 = new NRVec<T>[maxkrylov];
	}
else
	{
	s0 = new AuxStorage<T>;
	}

int i,j;

if(nroots>=maxkrylov) nroots =maxkrylov-1;
int  nroot=0;
int oldnroot;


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

NRVec<typename LA_traits<T>::normtype> alpha(maxkrylov),beta(maxkrylov-1);

//initial step
vec1.normalize();
if(incore) v0[0]=vec1; else s0->put(vec1,0); 
bigmat.gemv(0,vec2,trans,1,vec1); //avoid bigmat.operator*(vec), since that needs to allocate another n-sized vector
{
T tmp=vec2*vec1;
alpha[0]= LA_traits<T>::realpart(tmp);
if(LA_traits<T>::imagpart(tmp)>1e-6) laerror("matrix probably not hermitian in lanczos");
}
vec2.axpy(-alpha[0],vec1); 
typename LA_traits<T>::normtype anorm=abs(alpha[0]); //largest |alpha| and beta so far, a lower bound of the norm of the matrix

NRVec<typename LA_traits<T>::normtype> r(1); r[0]=alpha[0];
typename LA_traits<T>::normtype betanext=vec2.norm(); //norm of the last w vector, the next beta
NRMat<typename LA_traits<T>::normtype> smallV;
int krylovsize=1;
//iterative Lanczos
int it=0;
for(j=1; j<maxkrylov;++j)
	{
	++it;		
	if(it>maxit) {std::cout <<"too many interations in lanczos\n"; flag=1; goto finished;}
	++krylovsize;
	//extend the Krylov space (last w vector expected in vec2, last v vector in vec1)
	beta[j-1] = betanext;
	if(betanext > 1000*std::numeric_limits<typename LA_traits<T>::normtype>::epsilon()*anorm)
		{
		vec2 /= beta[j-1];
		if(betanext>anorm) anorm=betanext;
		}
	else
		{
		//the Krylov space is invariant, w is zero or rounding noise (its normalization would yield a vector which is not orthogonal to the previous ones)
		beta[j-1]=0;
		//generate an arbitrary vector and orthonormalize it to all previous v_j
		vec2.randomize(1.);
		for(int k=0; k<j; ++k)
			{
			T f;
			if(incore) 
				{
				f = v0[k].dot(vec2);
				vec2.axpy(-f,v0[k]);
				}
			else
				{
				NRVec<T> vec3(n);
				s0->get(vec3,k);
                                f = vec3.dot(vec2);
                                vec2.axpy(-f,vec3);
				}
			}
		vec2.normalize();
		}
	//vec2 now stores v_j
	if(incore) v0[j]=vec2; else s0->put(vec2,j);
	vec1 *= -beta[j-1];
	bigmat.gemv(1,vec1,trans,1,vec2);
	{
	T tmp=vec1*vec2;
	alpha[j]= LA_traits<T>::realpart(tmp);
	if(LA_traits<T>::imagpart(tmp)>1e-6) laerror("matrix probably not hermitian in lanczos");
	}
	if(abs(alpha[j])>anorm) anorm=abs(alpha[j]);
	vec1.axpy(-alpha[j],vec2);
	vec1.swap(vec2); //move new w vector to vec2, new v vector to vec1
	if(ghosts==2) //full reorthogonalization of the new w to all v_k, once more if its norm drops much ("twice is enough")
		{
		typename LA_traits<T>::normtype wnorm=vec2.norm();
		NRVec<T> vec3;
		if(!incore) vec3.resize(n);
		for(int pass=0; pass<2; ++pass)
			{
			for(int k=0; k<=j; ++k)
				{
				if(!incore) s0->get(vec3,k);
				const NRVec<T> &vk= incore? v0[k] : vec3;
				T f=vk.dot(vec2);
				vec2.axpy(-f,vk);
				}
			betanext=vec2.norm();
			if(betanext>0.7*wnorm) break;
			wnorm=betanext;
			}
		}
	else betanext=vec2.norm();

	//diagonalize the tridiagonal
	smallV.resize(j+1,j+1);
	r=alpha.subvector(0,j);
	NRVec<typename LA_traits<T>::normtype> rr=beta.subvector(0,j-1);
	diagonalize3(r,rr,&smallV); 
	if(ghosts==1 && j>=1) //keep one of numerically multiple eigenvalues (copies of a converged eigenvalue), that with the smallest residual
		{ //(the spurious eigenvalue test of Cullum and Willoughby is not used, it drops also true eigenvalues weakly represented in the start vector)
		const typename LA_traits<T>::normtype tol= 100*(j+1)*std::numeric_limits<typename LA_traits<T>::normtype>::epsilon()*std::max(abs(r[0]),abs(r[j]));
		NRVec<typename LA_traits<T>::normtype> rp(j+1);
		NRMat<typename LA_traits<T>::normtype> smallVp(j+1,j+1);
		int ngood=0;
		for(int i=0; i<=j; )
			{
			int k=i, best=i;
			while(k<j && r[k+1]-r[k]<=tol) {++k; if(abs(smallV(j,k))<abs(smallV(j,best))) best=k;}
			rp[ngood]=r[best];
			for(int l=0; l<=j; ++l) smallVp(l,ngood)=smallV(l,best);
			++ngood;
			i=k+1;
			}
		if(ngood<=j)
			{
			r=rp; r.resize(ngood,true);
			smallV=smallVp.submatrix(0,j,0,ngood-1);
			}
		}
	if(target) //resort eigenpairs by distance from the target
		{
		const int nr=r.size();
		NRVec<typename LA_traits<T>::normtype> key(nr);
		for(int i=0; i<nr; ++i) key[i] = abs(r[i] - *target);
		NRPerm<int> p(nr);
		key.sort(0,p);
	
		NRVec<typename LA_traits<T>::normtype> rp(nr);
		NRMat<typename LA_traits<T>::normtype> smallVp(j+1,nr);
		for(int i=0; i<nr; ++i)
			{
			rp[i]= r[p[i+1]-1];
			for(int k=0; k<=j; ++k) smallVp(k,i) = smallV(k,p[i+1]-1);
			}
		r = rp;
		smallV = smallVp;
		}

       	  if(verbose)
      	    {
	    for(int iroot=0; iroot<std::min(r.size(),nroots); ++iroot)
       	         {
       	         std::cout <<"Lanczos: iter="<<it <<" dim="<<krylovsize<<" root="<<iroot<<" eigenvalue="<<r[iroot]<<" residual="<<betanext*abs(smallV(j,iroot))<<"\n";
       	         }
       	   std::cout.flush();
       	   }
	//convergence test on the residual norms of the Ritz vectors, |H y - r y| = beta_{j+1} |smallV(j,iroot)|
	if(r.size()>=nroots)
		{
		bool conv=true;
		for(int  iroot=0; iroot<nroots; ++iroot)
			if(betanext*abs(smallV(j,iroot))>eps) conv=false;
		if(conv)
			{
			flag=0;
			goto converged;
			}
		}
	}
flag=1;
goto finished;

converged:
AuxStorage<typename LA_traits<T>::elementtype> *ev;
if(eivecsfile) ev = new AuxStorage<typename LA_traits<T>::elementtype>(eivecsfile);
if(verbose) {std::cout << "Lanczos converged in "<<it<<" iterations.\n"; std::cout.flush();}
for(nroot=0; nroot<nroots; ++nroot)
	{
        eivals[nroot]=r[nroot];
	if(eivecs || eivecsfile)
		{
		vec1=0;
		for(j=0; j<krylovsize; ++j )
			{
            		if(!incore) s0->get(vec2,j);
			vec1.axpy(smallV(j,nroot),incore?v0[j]:vec2);
			}
		vec1.normalize();
        	if(eivecs) eivecs[nroot]|=vec1;
		if(eivecsfile)
			{
			ev->put(vec1,nroot);
			}
		}
	}

if(eivecsfile) delete ev;


finished:
if(incore) {delete[] v0;}
else  {delete s0;}

if(flag) laerror("no convergence in lanczos");
}

//Block Lanczos diagonalization of a real symmetric or complex hermitean matrix, with full orthogonalization and thick restart
//(see the manual for the algorithm and references). The argument list is that of block_davidson().
//In each iteration the block z of up to blocksize vectors (default 0 = nroots) is added to the orthonormal basis and multiplied by
//the matrix; the products are orthogonalized to the whole basis, the coefficients being the new columns of the subspace matrix,
//and what remains is the next block: A V = V H + Z C with the coupling matrix C. No diagonal preconditioner is used
//(diagonalof() is needed only for the default start vectors), and only one set of vectors is stored.
//eps: threshold for the residual norms |A x - lambda x| = |C s| of the Ritz vectors x = V s, obtained without work on the vectors
//maxit: maximum number of iterations, each needs up to blocksize products of the matrix with a vector
//maxkrylov: when it is reached, the method restarts from the Ritz vectors of the nroots+blocksize best roots, keeping the next block;
//the restart costs few additional products, while the dense eigenproblem of the subspace matrix, solved in each iteration, grows
//with the third power of the dimension: therefore the default is only 200
//target: the roots are chosen and ordered by |(A-target) x|^2 = (lambda-target)^2 + |A x - lambda x|^2
//initguess, trans, the block gemv of the matrix class: as in block_davidson
//there is no ghosts argument as in lanczos(): the full orthogonalization leaves no spurious copies of eigenvalues, and
//eigenvalues with multiplicity up to the block size are found
//with incore=false still 2*blocksize+2 vectors are kept in memory
template <typename T, typename Matrix, typename E, typename G=void (*)(NRVec<T> &)>
void block_lanczos(const Matrix &bigmat, NRVec<E> &eivals, NRVec<T> *eivecs, const char *eivecsfile,
		int nroots=1,  const bool verbose=0, const double eps=LA_precision<typename LA_traits<T>::normtype>::eigensolver_eps(),
		const bool incore=1, int maxit=100, const int maxkrylov = 200,
		G initguess=NULL, const typename LA_traits<T>::normtype *target=NULL, const char trans='n', int blocksize=0)
{
typedef typename LA_traits<T>::normtype normtype;
if(!bigmat.issymmetric()) laerror("block_lanczos only for hermitean matrices");
if(trans!='n' && trans!='N' && trans!='t' && trans!='T' && trans!='c' && trans!='C') laerror("illegal trans in block_lanczos");
const int n=bigmat.nrows();
if ( n!= (int)bigmat.ncols()) laerror("non-square matrix in block_lanczos");
if(eivals.size()<nroots) laerror("too small eivals dimension in block_lanczos");
const int maxk=std::min(maxkrylov,n); //maximum dimension of the subspace
if(nroots<1 || nroots>maxk) laerror("illegal number of roots in block_lanczos");
if(blocksize<=0) blocksize=nroots;
if(blocksize>maxk) blocksize=maxk;
const int nkeep=std::max(nroots,std::min(nroots+blocksize,maxk-blocksize)); //dimension of the subspace after a restart

krylovvectors<T> v(maxk,incore); //orthonormal basis of the subspace
NRVec<NRVec<T> > z(blocksize),w(blocksize); //the next block and its products
NRVec<T> vec1,vec2(n);
NRMat<T> smallH(maxk,maxk),smallV,c(blocksize,maxk),b(blocksize,blocksize);
NRVec<normtype> r(maxk),res(maxk),nrm(blocksize),nrm0(blocksize),scale(blocksize);
NRVec<int> alive(blocksize);
smallH=0;
c.clear();

block_startvectors(bigmat,z,blocksize,initguess,target,vec2);

int k=0; //dimension of the subspace
int nz=blocksize; //number of vectors in the next block
int it;
for(it=0; it<=maxit; ++it)
{
if(k+nz>maxk) //restart from the Ritz vectors of the best roots: A Y = Y diag(lambda) + Z (C S)
	{
	if(k<=nkeep || nkeep+nz>maxk) laerror("maxkrylov too small in block_lanczos");
	v.transform(smallV,k,nkeep,vec1,vec2);
	NRMat<T> cnew(blocksize,maxk);
	cnew.clear();
	for(int l=0; l<nz; ++l) for(int i=0; i<nkeep; ++i)
		{
		T t=0;
		for(int j=0; j<k; ++j) t+= c(l,j)*smallV(j,i);
		cnew(l,i)=t;
		}
	c=cnew;
	smallH=0;
	for(int i=0; i<nkeep; ++i) smallH(i,i)=r[i];
	k=nkeep;
	if(verbose) {std::cout <<"Block Lanczos: restart with dim="<<k<<"\n"; std::cout.flush();}
	}

//products of the block with the matrix, the block joins the basis
{
const bool blockproduct=block_gemv(bigmat,&w[0],trans,&z[0],nz,0);
if(verbose && it==0) {std::cout <<"Block Lanczos: "<<(blockproduct?"block gemv of the matrix class":"repeated gemv")<<" is used\n"; std::cout.flush();}
}
for(int i=0; i<nz; ++i) v.put(z[i],k+i);
const int k0=k;
k+=nz;

//Orthogonalization of the products to the whole basis (Gram-Schmidt, repeated if the norm dropped much) and then to each other.
//The true remainder of the product i is kept as scale[i]*w[i] + sum_{l<i} b(l,i) w[l], so that the coefficients of the later passes,
//which act on normalized vectors, can be accumulated; a product which does not leave the subspace is dropped (alive[i]=0)
for(int i=0; i<nz; ++i)
	{
	scale[i]=1;
	alive[i]=1;
	nrm0[i]=w[i].norm();
	}
b=0;
for(int pass=0; pass<3; ++pass)
	{
	bool again=false;
	for(int i=0; i<nz; ++i) if(alive[i]) nrm[i]=w[i].norm();
	for(int j=0; j<k; ++j)
		{
		const NRVec<T> &vj=v.get(j,vec2);
		for(int i=0; i<nz; ++i) if(alive[i])
			{
			T h=vj*w[i]; //for complex the first one gets conjugated
			w[i].axpy(-h,vj);
			smallH(j,k0+i) += scale[i]*h;
			}
		}
	for(int i=0; i<nz; ++i) if(alive[i])
		{
		const normtype t=w[i].norm();
		if(scale[i]*t<=nrm0[i]*10*std::numeric_limits<normtype>::epsilon()) {alive[i]=0; continue;}
		if(t<0.7*nrm[i]) again=true;
		w[i] *= 1/t;
		scale[i] *= t;
		}
	if(!again) break;
	}
//the remainders one after another: each one is finished (orthogonal to the basis and to the previous ones also after a large drop of
//its norm) before the next ones are orthogonalized to it, otherwise their coefficients b would belong to a vector which still changes
for(int i=1; i<nz; ++i) if(alive[i])
	for(int pass=0; pass<3; ++pass)
		{
		if(pass) for(int j=0; j<k; ++j)
			{
			const NRVec<T> &vj=v.get(j,vec2);
			T h=vj*w[i];
			w[i].axpy(-h,vj);
			smallH(j,k0+i) += scale[i]*h;
			}
		for(int l=0; l<i; ++l) if(alive[l])
			{
			T h=w[l]*w[i];
			w[i].axpy(-h,w[l]);
			b(l,i) += scale[i]*h;
			}
		const normtype t=w[i].norm(); //of the norm 1 before
		if(scale[i]*t<=nrm0[i]*10*std::numeric_limits<normtype>::epsilon()) {alive[i]=0; break;}
		w[i] *= 1/t;
		scale[i] *= t;
		if(t>=0.7) break;
		}
for(int i=0; i<nz; ++i) for(int j=0; j<k0+i; ++j) smallH(k0+i,j) = LA_traits<T>::conjugate(smallH(j,k0+i)); //the matrix is hermitean

//the next block and its coupling to the basis
c.clear();
{
int m=0;
for(int i=0; i<nz; ++i) if(alive[i])
	{
	c(m,k0+i)=scale[i];
	for(int l=i+1; l<nz; ++l) c(m,k0+l)=b(i,l);
	z[m].swap(w[i]);
	++m;
	}
nz=m;
}

//Ritz pairs and their residual norms
smallV=smallH;
diagonalize(smallV,r,1,1,k); //ascending order
for(int i=0; i<k; ++i)
	{
	normtype t=0;
	for(int l=0; l<nz; ++l)
		{
		T u=0;
		for(int j=k0; j<k; ++j) u+= c(l,j)*smallV(j,i);
		t+= LA_traits<T>::sqrabs(u);
		}
	res[i]=std::sqrt(t);
	}
if(target)
	{
	//resort the eigenpairs by |(A-target) x|^2 = (lambda-target)^2 + |A x - lambda x|^2 rather than by |lambda-target|:
	//Ritz values inside the spectrum can be spurious (far from any eigenvalue, with a large residual) and would be chosen instead of eigenvalues
	NRVec<normtype> key(k);
	for(int i=0; i<k; ++i) key[i] = (r[i] - *target)*(r[i] - *target) + res[i]*res[i];
	NRPerm<int> p(k);
	key.sort(0,p);

	NRVec<normtype> rp(maxk),resp(maxk);
	NRMat<T> smallVp(maxk,maxk);
	for(int i=0; i<k; ++i)
		{
		rp[i]= r[p[i+1]-1];
		resp[i]= res[p[i+1]-1];
		for(int j=0; j<k; ++j) smallVp(j,i) = smallV(j,p[i+1]-1);
		}
	r = rp;
	res = resp;
	smallV = smallVp;
	}
if(verbose)
	{
	for(int i=0; i<std::min(k,nroots); ++i) std::cout <<"Block Lanczos: iter="<<it <<" dim="<<k<<" root="<<i<<" eigenvalue="<<r[i]<<" residual="<<res[i]<<"\n";
	std::cout.flush();
	}
if(k>=nroots)
	{
	bool conv=true;
	for(int i=0; i<nroots; ++i) if(!(res[i]<eps)) conv=false;
	if(conv) goto converged;
	}

if(nz==0) //the subspace is invariant: continue with an arbitrary vector orthogonal to it
	{
	if(k>=n) {std::cout<<"Block Lanczos: warning: the subspace is the whole space and the residuals are not below eps\n"; std::cout.flush(); goto converged;}
	z[0].resize(n);
	z[0].randomize(1.);
	for(int pass=0; pass<2; ++pass) for(int j=0; j<k; ++j)
		{
		const NRVec<T> &vj=v.get(j,vec2);
		T h=vj*z[0];
		z[0].axpy(-h,vj);
		}
	z[0].normalize();
	nz=1;
	}
}
laerror("no convergence in block_lanczos");

converged:
if(verbose) {std::cout << "Block Lanczos converged in "<<it<<" iterations.\n"; std::cout.flush();}
AuxStorage<typename LA_traits<T>::elementtype> *ev=NULL;
if(eivecsfile) ev = new AuxStorage<typename LA_traits<T>::elementtype>(eivecsfile);
vec1.resize(n);
for(int i=0; i<nroots; ++i)
	{
	eivals[i]=r[i];
	if(eivecs || eivecsfile)
		{
		vec1.clear();
		for(int j=0; j<k; ++j) vec1.axpy(smallV(j,i),v.get(j,vec2));
		vec1.normalize();
		if(eivecs) eivecs[i]|=vec1;
		if(eivecsfile) ev->put(vec1,i);
		}
	}
if(eivecsfile) delete ev;
} //block_lanczos


}//namespace
#endif
