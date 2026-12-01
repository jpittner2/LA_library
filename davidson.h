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
//@@@ for large krylov spaces >200 it can occur 'convergence problem in sygv/syev in diagonalize()'
//@@@options: overridesymmetric (for nrmat)
//@@@small matrix gdiagonalize - shift complex roots up (option to gdiagonalize?)
//@@@test gdiagonalize whether it sorts the roots and what for complex ones
//@@@implement start from larger Krylov space than a single vector - useful for multiroot solutions


//Davidson algorithm: J. Comput. Phys. 17, 87 (1975)


template <typename T, typename Matrix, typename E>
void davidson(const Matrix &bigmat, NRVec<E> &eivals, NRVec<T> *eivecs, const char *eivecsfile, 
		int nroots=1,  const bool verbose=0, const double eps=LA_precision<typename LA_traits<T>::normtype>::eigensolver_eps(),
	 	const bool incore=1, int maxit=100, const int maxkrylov = 500,
		void (*initguess)(NRVec<T> &)=NULL, const typename LA_traits<T>::normtype *target=NULL, const char trans='n')
{
bool flag=0;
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
typename LA_traits<T>::normtype vnorm= vec1.norm();
if(vnorm==0.) 
	{
	std::cout<<"Davidson: warning: zero Krylov vector encountered\n";
	std::cout.flush();
	goto converged; //Zero Krylov vector - for tiny matrices probably means converged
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
	if(vnorm2==0) 
		{
		std::cout<<"Davidson: warning: zero residual in orthogonalization\n";
        	std::cout.flush();
		goto converged; //nothing remained after orthogonalization
		}
	vec1 *= (1./vnorm2);
	} while (vnorm2<0.7 && ++sweep<3);
}

//here it is possible to apply some purification procedure if the eivector has to fulfill other conditions
//vec1.normalize(); //after the purification

++krylovsize; //enlarge Krylov space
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
