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
#ifndef _LA_NONCLASS_H_
#define _LA_NONCLASS_H_
#include "vec.h"
#include "smat.h"
#include "mat.h"
#include "la_traits.h"

namespace LA {

//MISC


//positive power for a general class
template<typename T>
T positive_power(const T &x, const int n)
{
if(n<=0) laerror("zero or negative n in positive_power");
int i=n;
if(i==1) return x;
T y,z;
z=x;
while(!(i&1))
        {
        z = z*z;
        i >>= 1;
        }
y=z;
while((i >>= 1)/*!=0*/)
                {
                z = z*z;
                if(i&1) y = y*z;
                }
return y;
}


//general integer power for a class providing identity() and inverse()
template<typename T>
T power(const T &x, const int n)
{
int i=n;
if(i==0) {T r(x); r.identity(); return r;}
T z;
if(i>0) z=x;
else {z=x.inverse(); i= -i;}
if(i==1) return z;
return positive_power(z,i);
}




template <class T>
const NRSMat<T> twoside_transform(const NRSMat<T> &S, const NRMat<T> &C, bool transp=0) //calculate C^dagger S C for symmetric/hermitian S
{
char tchar='t';
if(LA_traits<T>::is_complex()) tchar='c';
if(transp)
	{
	NRMat<T> tmp =  C * S;
	NRMat<T> result(C.nrows(),C.nrows());
	result.gemm((T)0,tmp,'n',C,tchar,(T)1);
	return NRSMat<T>(result);
	}
NRMat<T> tmp = S * C;
NRMat<T> result(C.ncols(),C.ncols());
result.gemm((T)0,C,tchar,tmp,'n',(T)1);
return NRSMat<T>(result);
}


template <class T>
const NRMat<T> twoside_transform(const NRMat<T> &S, const NRMat<T> &C, bool transp=0) //calculate C^dagger S C for non-symmetric S
{
char tchar='t';
if(LA_traits<T>::is_complex()) tchar='c';
if(transp)
	{
	NRMat<T> tmp =  C * S;
	NRMat<T> result(C.nrows(),C.nrows());
	result.gemm((T)0,tmp,'n',C,tchar,(T)1);
	return result;
	}
NRMat<T> tmp = S * C;
NRMat<T> result(C.ncols(),C.ncols());
result.gemm((T)0,C,tchar,tmp,'n',(T)1);
return result;
}




template <class T>
const NRMat<T> diagonalmatrix(const NRVec<T> &x)
{
int n=x.size();
NRMat<T> result((T)0,n,n);
T *p = result[0];
for(int j=0; j<n; j++) {*p  = x[j]; p+=(n+1);}
return result;
}


//more efficient commutator for a special case of full matrices
template<class T>
inline const NRMat<T> commutator ( const NRMat<T> &x, const NRMat<T> &y, const bool trx=0, const bool tryy=0)
{
NRMat<T> r(trx?x.ncols():x.nrows(), tryy?y.nrows():y.ncols());
r.gemm((T)0,x,trx?'t':'n',y,tryy?'t':'n',(T)1);
r.gemm((T)1,y,tryy?'t':'n',x,trx?'t':'n',(T)-1);
return r;
}

//more efficient commutator for a special case of full matrices
template<class T>
inline const NRMat<T> anticommutator ( const NRMat<T> &x, const NRMat<T> &y, const bool trx=0, const bool tryy=0)
{
NRMat<T> r(trx?x.ncols():x.nrows(), tryy?y.nrows():y.ncols());
r.gemm((T)0,x,trx?'t':'n',y,tryy?'t':'n',(T)1);
r.gemm((T)1,y,tryy?'t':'n',x,trx?'t':'n',(T)1);
return r;
}




//////////////////////
// LAPACK interface //
//////////////////////

#define declare_la(T) \
extern const  NRVec<T> diagofproduct(const NRMat<T> &a, const NRMat<T> &b,\
		bool trb=0, bool conjb=0); \
extern T trace2(const NRMat<T> &a, const NRMat<T> &b, bool trb=0); \
extern T trace2(const NRSMat<T> &a, const NRSMat<T> &b, const bool diagscaled=0);\
extern T trace2(const NRSMat<T> &a, const NRMat<T> &b, const bool diagscaled=0);\
extern T trace2(const NRMat<T> &a, const NRSMat<T> &b, const bool diagscaled=0);\
extern void linear_solve(NRMat<T> &a, NRMat<T> *b, T *det=0,int n=0); /*solve Ax^T=b^T (b is nrhs x n) */ \
extern void linear_solve(NRSMat<T> &a, NRMat<T> *b, T *det=0, int n=0); /*solve Ax^T=b^T (b is nrhs x n) */\
extern void linear_solve(NRMat<T> &a, NRVec<T> &b, T *det=0, int n=0); \
extern void linear_solve(NRSMat<T> &a, NRVec<T> &b, T *det=0, int n=0); \
extern int diagonalize(NRMat<T> &a, NRVec<LA_traits<T>::normtype> &w, const bool eivec=1, const bool corder=1, int n=0, NRMat<T> *b=NULL, const int itype=1, const LA_traits<T>::normtype singularity_thr=0); /*with b and singularity_thr>0: eigenvectors of b with eigenvalues <= singularity_thr times the largest one are removed (itype 1 only); returns the number of eigenpairs found (n if nothing is removed)*/ \
extern int diagonalize(NRSMat<T> &a, NRVec<LA_traits<T>::normtype> &w, NRMat<T> *v, const bool corder=1, int n=0, NRSMat<T> *b=NULL, const int itype=1, const LA_traits<T>::normtype singularity_thr=0);\
extern void singular_decomposition(NRMat<T> &a, NRMat<T> *u, NRVec<LA_traits<T>::normtype> &s, NRMat<T> *v, const bool vnotdagger=0, int m=0, int n=0); \

/*NOTE!!! all versions of diagonalize DESTROY A and generalized diagonalize also B matrix */

declare_la(double)
declare_la(std::complex<double>)
declare_la(float)
declare_la(std::complex<float>)



//svd_solve without contamination from nullspace, b is n x nrhs, result returns in b, A is destroyed
template<typename T>
NRVec<T> svd_solve(NRMat<T> &a, const NRVec<T> &b, typename LA_traits<T>::normtype thres=LA_precision<typename LA_traits<T>::normtype >::svd_threshold(), int *nullity = NULL)
{
if(b.size()!=a.nrows()) laerror("size mismatch in svd_solve");
if(nullity) *nullity=0;
NRVec<typename LA_traits<T>::normtype > w(a.ncols());
NRMat<T> u(a.nrows(),a.ncols());
NRMat<T> vt(a.ncols(),a.ncols());
singular_decomposition(a,&u,w,&vt,false);
NRVec<T> utb(a.ncols());
utb.gemv((T)0,u,'c',(T)1,b); //U^H b
for(int i=0; i<w.size(); ++i) 
	{
	if(w[i]>thres) utb[i] /= w[i];
	else {utb[i]=0; if(nullity) ++*nullity;}
	}
NRVec<T> res(a.ncols());
res.gemv((T)0,vt,'c',(T)1,utb); //V W^-1 U^H b, vt contains V^H
return res;
}


template<typename T>
NRMat<T> svd_solve(NRMat<T> &a, const NRMat<T> &b, typename LA_traits<T>::normtype thres=LA_precision<typename LA_traits<T>::normtype >::svd_threshold(), int *nullity = NULL)
{
if(b.nrows()!=a.nrows()) laerror("size mismatch in svd_solve");
if(nullity) *nullity=0;
NRVec<typename LA_traits<T>::normtype > w(a.ncols());
NRMat<T> u(a.nrows(),a.ncols());
NRMat<T> vt(a.ncols(),a.ncols());
singular_decomposition(a,&u,w,&vt,false);
NRVec<T> ww(w.size());
for(int i=0; i<w.size(); ++i)
	{
	if(w[i]>thres)   ww[i] =  1./w[i];
	else {ww[i]=0; if(nullity) ++*nullity;}
	}
NRMat<T> utb(a.ncols(),b.ncols());
utb.gemm((T)0,u,'c',b,'n',(T)1);
utb.diagmultl(ww);
NRMat<T> res(a.ncols(),b.ncols());
res.gemm((T)0,vt,'c',utb,'n',(T)1);
return res;
}



// Separate declarations
//general nonsymmetric matrix and generalized diagonalization
//corder =0 ... C rows are eigenvectors, =1 ... C columns are eigenvectors
extern void gdiagonalize(NRMat<double> &a, NRVec<double> &wr, NRVec<double> &wi,
		NRMat<double> *vl=NULL, NRMat<double> *vr=NULL, const bool corder=1, int n=0, const int sorttype=0, const int biorthonormalize=0,
		NRMat<double> *b=NULL, NRVec<double> *beta=NULL); //this used real storage of eigenvectors like dgeev: for a complex pair (i,i+1) the eigenvector of w_i is Re + i Im = vector i + i*vector i+1
extern void gdiagonalize(NRMat<float> &a, NRVec<float> &wr, NRVec<float> &wi,
		NRMat<float> *vl=NULL, NRMat<float> *vr=NULL, const bool corder=1, int n=0, const int sorttype=0, const int biorthonormalize=0,
		NRMat<float> *b=NULL, NRVec<float> *beta=NULL);

template<typename T>
extern void gdiagonalize(NRMat<T> &a, NRVec<typename LA_traits<T>::complextype > &w,
		 NRMat<typename LA_traits<T>::complextype > *vl=NULL, NRMat<typename LA_traits<T>::complextype > *vr=NULL,
		 const bool corder=1, int n=0, const int sorttype=0, const int biorthonormalize=0,
		NRMat<T> *b=NULL, NRVec<T> *beta=NULL); //eigenvectors are stored in complex matrices for T both double and complex

//for compatibility in davidson
extern void gdiagonalize(NRMat<std::complex<double> > &a, NRVec<double> &wr, NRVec<double> &wi,
                NRMat<std::complex<double> > *vl=NULL, NRMat<std::complex<double> > *vr=NULL, const bool corder=1, int n=0, const int sorttype=0, const int biorthonormalize=0,
                NRMat<std::complex<double> > *b=NULL, NRVec<std::complex<double> > *beta=NULL);
extern void gdiagonalize(NRMat<std::complex<float> > &a, NRVec<float> &wr, NRVec<float> &wi,
                NRMat<std::complex<float> > *vl=NULL, NRMat<std::complex<float> > *vr=NULL, const bool corder=1, int n=0, const int sorttype=0, const int biorthonormalize=0,
                NRMat<std::complex<float> > *b=NULL, NRVec<std::complex<float> > *beta=NULL);

//Joint approximate diagonalization of real symmetric matrices A_k of the same dimension n by one orthogonal matrix U:
//maximizes f = sum_k sum_i (U^T A_k U)_ii^2, i.e. minimizes the off-diagonal elements, by sweeps of Jacobi rotations with the
//closed-form angle (J.-F. Cardoso, A. Souloumiac, SIAM J. Matrix Anal. Appl. 17, 161 (1996)). In quantum chemistry it is the
//localization of orbitals (C. Edmiston, K. Ruedenberg, Rev. Mod. Phys. 35, 457 (1963)): Foster-Boys with the three dipole
//matrices, Pipek-Mezey with the matrices of the atomic populations.
//a: the matrices, on return U^T A_k U
//u: NULL, or a matrix with n columns: the rotations are applied to its columns, u <- u U (a unit matrix gives U)
//tol: absolute tolerance, converged when one sweep increases f by no more than tol (tol=0: until no rotation exceeds the rounding errors)
//returns the number of sweeps; laerror if not converged in maxsweeps
//explicitly instantiated for double and float
template<typename T>
extern int joint_diagonalize(NRVec<NRSMat<T> > &a, NRMat<T> *u, const T tol, const int maxsweeps=100);

//product form of a general nonsingular square matrix by Gauss-Jordan elimination with partial pivoting:
//a = P E_1 E_2 ... E_n, where the elementary matrix E_k is the unit matrix with its column k replaced by the column k of the matrix t
//(E_k x has the elements t_kk x_k and x_i + t_ik x_k for i != k; its inverse is the matrix of the same kind with the column
//elements 1/t_kk and -t_ik/t_kk, so that t gives also the product form of the inverse, a^-1 = E_n^-1 ... E_1^-1 P^-1)
//a: on return overwritten by t
//p: the row permutation P, a = (E_1 E_2 ... E_n).permuted_rows(p), i.e. the row i of the product is the row p[i] of a (indices of p from 1)
//returns the determinant of a; laerror for a singular matrix
//explicitly instantiated for double, float and their complex types
template<typename T>
extern T column_factorize(NRMat<T> &a, NRPerm<int> &p);

//diagonalization of a hermitian matrix of order 2n with the time-reversal (quaternion) structure a = [[A,B],[-B^*,A^*]], A hermitian,
//B antisymmetric, i.e. of an operator commuting with the antiunitary K, K^2 = -1, in a basis of Kramers pairs e_i, e_n+i = K e_i
//(K e_n+i = -e_i; K (x;y) = (-y^*;x^*)); every eigenvalue is doubly degenerate, the eigenvectors are returned as Kramers pairs
//by Jacobi rotations which commute with K, in complex arithmetics: for a pair p,q the 2x2 block (a_pq, a_p,n+q; -a_p,n+q^*, a_pq^*) is r times
//a unitary matrix, which is absorbed in the basis of q, then p and q are rotated by the real angle of the ordinary Jacobi method
//a: only the upper triangles i<=j of A and B (elements a(i,j) and a(i,n+j), i<=j<n) are referenced; on return, if eivec, the column i<n
//	holds the eigenvector u_i and the column n+i its partner K u_i, otherwise a is destroyed
//w: the n eigenvalues in ascending order
//explicitly instantiated for double and float
template<typename T>
extern void diagonalize_kramers(NRMat<std::complex<T> > &a, NRVec<T> &w, const bool eivec=true);

//diagonalization of symmetric real tridiagonal matrix
extern void diagonalize3(NRVec<double> &d, NRVec<double> &d1, NRMat<double> *v, const bool corder=1, int n0=0);
extern void diagonalize3(NRVec<float> &d, NRVec<float> &d1, NRMat<float> *v, const bool corder=1, int n0=0);

//complex,real,imaginary parts of various entities
template<typename T>
extern const typename LA_traits<T>::realtype realpart(const T&);
template<typename T>
extern const typename LA_traits<T>::realtype imagpart(const T&);
template<typename T>
extern const typename LA_traits<T>::complextype realmatrix (const T&);
template<typename T>
extern const typename LA_traits<T>::complextype imagmatrix (const T&);
template<typename T>
extern const typename LA_traits<T>::complextype complexmatrix (const T&, const T&);

//Cholesky decomposition
extern void cholesky(NRMat<double> &a, bool upper=1);
extern void cholesky(NRMat<std::complex<double> > &a, bool upper=1);
extern void cholesky(NRMat<float> &a, bool upper=1);
extern void cholesky(NRMat<std::complex<float> > &a, bool upper=1);

//inverse by means of linear solve, pass by value to preserve argument intact
template<typename T>
const NRMat<T> calcinverse(NRMat<T> a, T *det=NULL)
{
	if(a.nrows()!=a.ncols()) laerror("inverse() for non-square matrix");
	NRMat<T> result(a.nrows(),a.nrows());
	result = (T)1.;
	a.copyonwrite();
	linear_solve(a, &result, det);
	result.transposeme(); //tested with noncblas
	return result;
}


//inverse by means of SVD , pass by value to preserve argument intact
template<typename T>
const NRMat<T> calcsvdinverse(NRMat<T> a, typename LA_traits<T>::normtype thr=0, bool do_absadjoint=false)
{
        if(a.nrows()!=a.ncols()) laerror("svdinverse() for non-square matrix");
	int n=a.nrows();
        a.copyonwrite();
	NRMat<T> u(n,n),v(n,n);
	NRVec<typename LA_traits<T>::normtype > w(n),s(n);
	singular_decomposition(a,&u,w,&v,true);
	if(do_absadjoint) //absadjoint matrix - missing det(U)*det(V) to be full adjoint - a sign or complex phase
		{
		for(int i=0; i<n; ++i)
			{
			s[i] = 1;
			for(int j=0; j<n; ++j) if(j!=i) s[i] *= w[j];
			}
		}
	else //inverse
		for(int i=0; i<n; ++i) s[i] = (w[i]<thr)? 0. : 1./w[i];
	v.diagmultr(s);
	u.transposeme();
	u.conjugateme(); //A = U W V^H, hence A^-1 = V W^-1 U^H
        return v*u; //could use gemm instead of separate transpose too
}


//pivot transform (exchange, sweep operator) of a matrix with respect to the square block b=a(rows,cols):
//from y = a x it expresses (x_cols, y_otherrows) by (y_rows, x_othercols); with rows==cols it is the principal pivot transform
//the result has the dimensions of a and the blocks stay at their places:
//r(rows,cols) = b^-1, r(rows,othercols) = -b^-1 a(rows,othercols),
//r(otherrows,cols) = a(otherrows,cols) b^-1, r(otherrows,othercols) = a(otherrows,othercols) - a(otherrows,cols) b^-1 a(rows,othercols) (Schur complement)
//det, if not NULL, returns the determinant of b
template<typename T>
const NRMat<T> pivot_transform(const NRMat<T> &a, const NRVec<int> &rows, const NRVec<int> &cols, T *det=NULL)
{
	const int k=rows.size();
	if(k!=cols.size()) laerror("pivot_transform() for non-square pivot block");
	if(k==0) {if(det) *det=(T)1; return a;}
	NRVec<int> other[2]; //complementary lists of rows and columns
	for(int rc=0; rc<2; ++rc)
		{
		const NRVec<int> &sel = rc?cols:rows;
		const int n = rc?a.ncols():a.nrows();
		NRVec<char> used((char)0,n);
		for(int i=0; i<k; ++i)
			{
			if(sel[i]<0||sel[i]>=n) laerror("bad index in pivot_transform()");
			if(used[sel[i]]) laerror("repeated index in pivot_transform()");
			used[sel[i]]=1;
			}
		other[rc].resize(n-k);
		int j=0;
		for(int i=0; i<n; ++i) if(!used[i]) other[rc][j++]=i;
		}
	NRMat<T> r(a.nrows(),a.ncols());
	const NRMat<T> binv = calcinverse(a.submatrix(rows,cols),det);
	r.storesubmatrix(rows,cols,binv);
	NRMat<T> y; //-b^-1 a(rows,othercols)
	if(other[1].size())
		{
		y.resize(k,other[1].size());
		y.gemm((T)0,binv,'n',a.submatrix(rows,other[1]),'n',(T)-1);
		r.storesubmatrix(rows,other[1],y);
		}
	if(other[0].size())
		{
		const NRMat<T> a21 = a.submatrix(other[0],cols);
		r.storesubmatrix(other[0],cols,a21*binv);
		if(other[1].size())
			{
			NRMat<T> s = a.submatrix(other[0],other[1]);
			s.gemm((T)1,a21,'n',y,'n',(T)1);
			r.storesubmatrix(other[0],other[1],s);
			}
		}
	return r;
}


//several matrix norms: norm = '1' or 'O' (max column sum), 'I' (max row sum), 'F' or 'E' (Frobenius), 'M' (max abs element)
template<class MAT>
typename LA_traits<MAT>::normtype MatrixNorm(const MAT  &A, const char norm);

//condition number ||A|| ||A^-1|| for norm '1'/'O' or 'I' (LAPACK estimate: a lower bound, usually exact; infinity for a singular matrix)
template<class MAT>
typename LA_traits<MAT>::normtype CondNumber(const MAT  &A, const char norm);

//determinant by the LAPACK decomposition without right-hand sides (getrf, sptrf, hptrf), destructive on input
template<class MAT>
const typename LA_traits<MAT>::elementtype lapack_determinant_destroy(MAT &a) //passed by reference
{
typename LA_traits<MAT>::elementtype det;
if(a.nrows()!=a.ncols()) laerror("determinant of non-square matrix");
linear_solve(a,NULL,&det);
return det;
}

//determinant by Gauss elimination with partial pivoting coded inline, destructive on input
//no LAPACK call: for small matrices it is several times faster than lapack_determinant_destroy()
template<typename T>
const T small_determinant_destroy(NRMat<T> &a)
{
const int n=a.nrows();
if(n!=a.ncols()) laerror("determinant of non-square matrix");
a.copyonwrite();
T det=(T)1;
for(int i=0; i<n; ++i)
	{
	int p=i;
	typename LA_traits<T>::normtype big=LA_traits<T>::abs2(a(i,i));
	for(int k=i+1; k<n; ++k) {const typename LA_traits<T>::normtype t=LA_traits<T>::abs2(a(k,i)); if(t>big) {big=t; p=k;}}
	if(!(big>=LA_precision<typename LA_traits<T>::normtype>::det_tiny())) return (T)0; //singular (or not finite), as in linear_solve
	T *ai=a[i];
	if(p!=i)
		{
		T *ap=a[p];
		for(int l=i; l<n; ++l) {const T t=ai[l]; ai[l]=ap[l]; ap[l]=t;}
		det= -det;
		}
	det*=ai[i];
	for(int k=i+1; k<n; ++k)
		{
		T *ak=a[k];
		const T f=ak[i]/ai[i];
		for(int l=i+1; l<n; ++l) ak[l]-=f*ai[l];
		}
	}
return det;
}

//largest dimension for which determinant_destroy() of a general matrix uses the inline elimination
//(measured crossover with OpenBLAS between 48 and 64; the reference LAPACK was not faster even at 256)
#ifndef LA_SMALL_DETERMINANT
#define LA_SMALL_DETERMINANT 48
#endif

//general determinant destructive on input 
template<class MAT>
const typename LA_traits<MAT>::elementtype determinant_destroy(MAT &a) //passed by reference 
{
return lapack_determinant_destroy(a);
}

template<typename T>
const T determinant_destroy(NRMat<T> &a)
{
return a.nrows()<=LA_SMALL_DETERMINANT ? small_determinant_destroy(a) : lapack_determinant_destroy(a);
}

//general determinant
template<class MAT>
const typename LA_traits<MAT>::elementtype determinant(MAT a)//passed by value
{
a.copyonwrite();
return determinant_destroy(a);
}


//------------------------------------------------------------------------------
// solves set of linear equations using gesvx
// input:
//	A		double precision matrix of dimension nn x mm, where min(nn, mm) >= n
//	B		double prec. array dimensioned as nrhs x n
//	rhsCount	nrhs - count of right hand sides
//	eqCount	n - count of equations
//	eq		use equilibration of matrix A before solving
//	saveA		if set, do no overwrite A if equilibration in effect
//	rcond		if not NULL, store the returned rcond value from dgesvx
// output:
//	solution is stored in B
//	the info parameter of gesvx is returned (see man dgesvx)
//------------------------------------------------------------------------------
template<class T>
int linear_solve_x(NRMat<T> &A, T *B, const int rhsCount, const int eqCount, const bool eq, const bool saveA, typename LA_traits<T>::normtype *rcond);


//------------------------------------------------------------------------------
// for given square matrices A, B computes X = AB^{-1} as follows
// 	XB = A => B^TX^T = A^T
// input:
//	_A		double precision matrix of dimension nn x nn
//	_B		double prec. matrix of dimension nn x nn
//	_useEq		use equilibration suitable for badly conditioned matrices
//	_rcond		if not NULL, store the returned value of rcond fromd dgesvx
// output:
//	solution is stored in _B
//	the info parameter of dgesvx is returned (see man dgesvx)
//------------------------------------------------------------------------------
template<class T>
int multiply_by_inverse(NRMat<T> &A, NRMat<T> &B, bool useEq=false, typename LA_traits<T>::normtype *rcond=NULL);


//general submatrix, INDEX will typically be NRVec<int> or even int*
//NOTE: in order to check consistency between nrows and rows in rows is a NRVec
//some advanced metaprogramming would be necessary
//application: e.g. ignoresign=true, equalsigns=true, indexshift= -1 ... elements of Slater overlaps for RHF

template<class MAT, class INDEX>
const NRMat<typename LA_traits<MAT>::elementtype> submatrix(const MAT a, const int nrows, const INDEX rows, const int ncols, const INDEX cols, int indexshift=0, bool ignoresign=false, bool equalsigns=false)
{
NRMat<typename LA_traits<MAT>::elementtype> r(nrows,ncols);

if(equalsigns) //make the element zero if signs of both indices are opposite
{
if(ignoresign)
{
for(int i=0; i<nrows; ++i)
        for(int j=0; j<ncols; ++j)
                r(i,j) = rows[i]*cols[j]<0?0.:a(std::abs(rows[i])+indexshift,std::abs(cols[j])+indexshift);
}
else
{
for(int i=0; i<nrows; ++i)
        for(int j=0; j<ncols; ++j)
                r(i,j) = rows[i]*cols[j]<0?0.:a(rows[i]+indexshift,cols[j]+indexshift);
}
}
else
{
if(ignoresign)
{
for(int i=0; i<nrows; ++i)
        for(int j=0; j<ncols; ++j)
                r(i,j) = a(std::abs(rows[i])+indexshift,std::abs(cols[j])+indexshift);
}
else
{
for(int i=0; i<nrows; ++i)
	for(int j=0; j<ncols; ++j)
		r(i,j) = a(rows[i]+indexshift,cols[j]+indexshift);
}
}

return r;
}


//auxiliary routine to adjust eigenvectors to guarantee real logarithm
extern void adjustphases(NRMat<double> &v);
extern void adjustphases(NRMat<float> &v);


//declaration of template interface to cblas routines with full options available
//just to facilitate easy change between float, double, complex in a user code
//very incomplete, add new ones as needed
template<class T> inline void xcopy(int n, const T *x, int incx, T *y, int incy);
template<class T> inline void xaxpy(int n, const T &a, const T *x, int incx, T *y, int incy);
template<class T> inline T xdot(int n, const T *x, int incx, const T *y, int incy, bool conjugate=true); //sum conj(x_i) y_i, for complex T without conjugation if !conjugate
template<class T> inline void xgemm(const char transa, const char transb, int m, int n, int k, const T &alpha, const T *a, int lda, const T *b, int ldb, const T &beta, T *c, int ldc); //C(m,n) = alpha op(A)(m,k) op(B)(k,n) + beta C in the row-major storage of NRMat (lda etc. = number of columns of the stored matrices), trans 'n', 't' or 'c'; e.g. for a multiplication restricted to the leading rows of matrices

//specialized definitions have to be in the header file to be inlineable, eliminating any runtime overhead

template<>
inline void xcopy<double> (int n, const double *x, int incx, double *y, int incy)
{
cblas_dcopy(n, x, incx, y, incy);
}

template<>
inline void xaxpy<double>(int n, const double &a, const double *x, int incx, double *y, int incy)
{
cblas_daxpy(n, a, x, incx, y, incy);
}

template<>
inline double xdot<double>(int n, const double *x, int incx, const double *y, int incy, bool conjugate)
{
return cblas_ddot(n,x,incx,y,incy);
}

template<>
inline void xcopy<float> (int n, const float *x, int incx, float *y, int incy)
{
cblas_scopy(n, x, incx, y, incy);
}

template<>
inline void xaxpy<float>(int n, const float &a, const float *x, int incx, float *y, int incy)
{
cblas_saxpy(n, a, x, incx, y, incy);
}

template<>
inline float xdot<float>(int n, const float *x, int incx, const float *y, int incy, bool conjugate)
{
return cblas_sdot(n,x,incx,y,incy);
}

template<>
inline std::complex<double> xdot<std::complex<double> >(int n, const std::complex<double> *x, int incx, const std::complex<double> *y, int incy, bool conjugate)
{
std::complex<double> r;
if(conjugate) cblas_zdotc_sub(n, x, incx, y, incy, &r);
else cblas_zdotu_sub(n, x, incx, y, incy, &r);
return r;
}

template<>
inline std::complex<float> xdot<std::complex<float> >(int n, const std::complex<float> *x, int incx, const std::complex<float> *y, int incy, bool conjugate)
{
std::complex<float> r;
if(conjugate) cblas_cdotc_sub(n, x, incx, y, incy, &r);
else cblas_cdotu_sub(n, x, incx, y, incy, &r);
return r;
}

template<>
inline void xaxpy<std::complex<double> >(int n, const std::complex<double> &a, const std::complex<double> *x, int incx, std::complex<double> *y, int incy)
{
cblas_zaxpy(n, &a, x, incx, y, incy);
}

template<>
inline void xaxpy<std::complex<float> >(int n, const std::complex<float> &a, const std::complex<float> *x, int incx, std::complex<float> *y, int incy)
{
cblas_caxpy(n, &a, x, incx, y, incy);
}

inline CBLAS_TRANSPOSE xgemm_trans(const char trans)
{
switch(tolower(trans))
	{
	case 'n': return CblasNoTrans;
	case 't': return CblasTrans;
	case 'c': return CblasConjTrans;
	}
laerror("illegal trans in xgemm");
return CblasNoTrans;
}

template<>
inline void xgemm<double>(const char transa, const char transb, int m, int n, int k, const double &alpha, const double *a, int lda, const double *b, int ldb, const double &beta, double *c, int ldc)
{
cblas_dgemm(CblasRowMajor, xgemm_trans(transa), xgemm_trans(transb), m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template<>
inline void xgemm<float>(const char transa, const char transb, int m, int n, int k, const float &alpha, const float *a, int lda, const float *b, int ldb, const float &beta, float *c, int ldc)
{
cblas_sgemm(CblasRowMajor, xgemm_trans(transa), xgemm_trans(transb), m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template<>
inline void xgemm<std::complex<double> >(const char transa, const char transb, int m, int n, int k, const std::complex<double> &alpha, const std::complex<double> *a, int lda, const std::complex<double> *b, int ldb, const std::complex<double> &beta, std::complex<double> *c, int ldc)
{
cblas_zgemm(CblasRowMajor, xgemm_trans(transa), xgemm_trans(transb), m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc);
}

template<>
inline void xgemm<std::complex<float> >(const char transa, const char transb, int m, int n, int k, const std::complex<float> &alpha, const std::complex<float> *a, int lda, const std::complex<float> *b, int ldb, const std::complex<float> &beta, std::complex<float> *c, int ldc)
{
cblas_cgemm(CblasRowMajor, xgemm_trans(transa), xgemm_trans(transb), m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc);
}



//debugging aid: reconstruct an explicit matrix from the implicit version
//which provides gemv only
template<typename M, typename T>
NRMat<T> reconstructmatrix(const M &implicitmat)
{
NRMat<T> r(implicitmat.nrows(),implicitmat.ncols());
NRVec<T> rhs(0.,implicitmat.ncols());
NRVec<T> tmp(implicitmat.nrows());
for(int i=0; i<implicitmat.ncols(); ++i)
	{
	rhs[i]=1.;
	implicitmat.gemv(0.,tmp,'n',1.,rhs);
	for(int j=0; j<implicitmat.nrows(); ++j) r(j,i)=tmp[j];
	rhs[i]=0.;
	}
return r;
}


//matrix functions via diagonalization

extern NRMat<double> realmatrixfunction(NRMat<double> a, double (*f) (double)); //a has to by in fact symmetric
extern NRMat<std::complex<double> > complexmatrixfunction(NRMat<double> a, double (*fre) (double), double (*fim) (double)); //a has to by in fact symmetric
extern NRMat<float> realmatrixfunction(NRMat<float> a, float (*f) (float)); //a has to by in fact symmetric
extern NRMat<std::complex<float> > complexmatrixfunction(NRMat<float> a, float (*fre) (float), float (*fim) (float)); //a has to by in fact symmetric

template<typename T> 
NRMat<T> matrixfunction(NRSMat<T> a, typename LA_traits<T>::normtype (*f) (typename LA_traits<T>::normtype)) //of symmetric/hermitian matrix
{
	int n = a.nrows();
	NRVec<typename LA_traits<T>::normtype > w(n);
	NRMat<T> v(n, n);
	diagonalize(a, w, &v, 0);

	for (int i=0; i<a.nrows(); i++) w[i] = (*f)(w[i]);
	NRMat<T> u = v;
	NRVec<T> ww=w; //diagmultl needs same type
	v.diagmultl(ww);
	NRMat<T> r(n, n);
	r.gemm(0.0, u, 't', v, 'n', 1.0); //gemm will use 'c' for complex ones 
	return r;
}


template<typename T>
extern NRMat<T> matrixfunction(NRMat<T> a, typename LA_traits<T>::complextype (*f)(const typename LA_traits<T>::complextype &)) //of a general real/complex matrix
{
	int n = a.nrows();
	NRVec<typename LA_traits<T>::complextype > w(n);
	NRMat<typename LA_traits<T>::complextype > u(n,n),v(n,n);

#ifdef debugmf
NRMat<typename LA_traits<T>::complextype > a0=a;
#endif

        gdiagonalize<T>(a, w, &u, &v, false,n,0,false,NULL,NULL);//a gets destroyed, eigenvectors are rows
        NRVec< typename LA_traits<T>::complextype > z = diagofproduct(u, v, 1, 1);

#ifdef debugmf
std::cout <<"TEST matrixfunction\n"<<w<<u<<v<<z;
std::cout <<"TEST matrixfunction1 "<< u*a0 - diagonalmatrix(w)*u<<std::endl;
std::cout <<"TEST matrixfunction2 "<< a0*v.transpose(1) - v.transpose(1)*diagonalmatrix(w)<<std::endl;
std::cout <<"TEST matrixfunction3 "<< u*v.transpose(1)<<diagonalmatrix(z)<<std::endl;
#endif

NRVec< typename LA_traits<T>::complextype > wz(n);
for (int i=0; i<a.nrows(); i++) wz[i] = w[i]/z[i];

#ifdef debugmf
std::cout <<"TEST matrixfunction4 "<< a0<< v.transpose(true)*diagonalmatrix(wz)*u<<std::endl;
#endif

        for (int i=0; i<a.nrows(); i++) w[i] = (*f)(w[i])/z[i];
        u.diagmultl(w);

        NRMat< typename LA_traits<T>::complextype > r(n, n);
        r.gemm(0.0, v, 'c', u, 'n', 1.0);
	return (NRMat<T>) r; //convert back to real if applicable by the explicit decomplexifying constructor; it is NOT checked to which accuracy the imaginary part is actually zero
}




extern std::complex<double> sqrtinv(const std::complex<double> &);
extern double sqrtinv(const double);
extern std::complex<float> sqrtinv(const std::complex<float> &);
extern float sqrtinv(const float);

//functions on matrices
inline NRMat<double>  sqrt(const NRSMat<double> &a) { return matrixfunction(a,&std::sqrt); }
inline NRMat<double>  sqrtinv(const NRSMat<double> &a) { return matrixfunction(a,&sqrtinv); }
inline NRMat<double>  realsqrt(const NRMat<double> &a) { return realmatrixfunction(a,&std::sqrt); }
inline NRMat<double>  realsqrtinv(const NRMat<double> &a) { return realmatrixfunction(a,&sqrtinv); }
inline NRMat<double>  log(const NRSMat<double> &a) { return matrixfunction(a,&std::log); }
extern NRMat<double> log(const NRMat<double> &a);
extern NRMat<std::complex<double> > log(const NRMat<std::complex<double> > &a);
extern NRMat<std::complex<double> > exp0(const NRMat<std::complex<double> > &a);
extern NRMat<std::complex<double> > copytest(const NRMat<std::complex<double> > &a);
extern NRMat<double> copytest(const NRMat<double> &a);
extern NRMat<double> exp0(const NRMat<double> &a);
inline NRMat<float>  sqrt(const NRSMat<float> &a) { return matrixfunction(a,&std::sqrt); }
inline NRMat<float>  sqrtinv(const NRSMat<float> &a) { return matrixfunction(a,&sqrtinv); }
inline NRMat<float>  realsqrt(const NRMat<float> &a) { return realmatrixfunction(a,&std::sqrt); }
inline NRMat<float>  realsqrtinv(const NRMat<float> &a) { return realmatrixfunction(a,&sqrtinv); }
inline NRMat<float>  log(const NRSMat<float> &a) { return matrixfunction(a,&std::log); }
extern NRMat<float> log(const NRMat<float> &a);
extern NRMat<std::complex<float> > log(const NRMat<std::complex<float> > &a);
extern NRMat<std::complex<float> > exp0(const NRMat<std::complex<float> > &a);
extern NRMat<std::complex<float> > copytest(const NRMat<std::complex<float> > &a);
extern NRMat<float> copytest(const NRMat<float> &a);
extern NRMat<float> exp0(const NRMat<float> &a);


}//namespace
#endif
