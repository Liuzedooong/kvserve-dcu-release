/* Minimal old-image io_uring READV helper. One persistent ring per I/O thread.
 * No SQPOLL, no external liburing, no buffer ownership transfer. Every submitted
 * read is drained, including CQE errors, before returning to the Python owner.
 */
#define _GNU_SOURCE
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <poll.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

struct kv_read { const struct iovec *iov; unsigned count; uint64_t offset, expected; };
_Static_assert(sizeof(struct kv_read)==32,"kv_read ABI requires the validated 64-bit image");
struct ring {
    int fd; void *sq,*cq; struct io_uring_sqe *sqes;
    size_t sq_size,cq_size,sqe_size; int shared;
    unsigned *head,*tail,*mask,*array,*cq_head,*cq_tail,*cq_mask;
    struct io_uring_cqe *cqes;
};
static pthread_key_t key; static pthread_once_t once=PTHREAD_ONCE_INIT; static int key_error;
static void destroy(void *value) {
    struct ring *r=value; if(!r)return;
    if(r->sqes && r->sqes!=MAP_FAILED)munmap(r->sqes,r->sqe_size);
    if(r->cq && r->cq!=MAP_FAILED && !r->shared)munmap(r->cq,r->cq_size);
    if(r->sq && r->sq!=MAP_FAILED)munmap(r->sq,r->sq_size);
    if(r->fd>=0)close(r->fd);
    free(r);
}
static void make_key(void) { key_error=pthread_key_create(&key,destroy); }
static struct ring *get_ring(void) {
    pthread_once(&once,make_key);if(key_error){errno=key_error;return NULL;}
    struct ring *r=pthread_getspecific(key);
    if(r)return r;
    r=calloc(1,sizeof(*r));if(!r)return NULL;r->fd=-1;
    struct io_uring_params p;memset(&p,0,sizeof(p));
    r->fd=syscall(__NR_io_uring_setup,128,&p);if(r->fd<0)goto fail;
    r->sq_size=p.sq_off.array+p.sq_entries*sizeof(unsigned);
    r->cq_size=p.cq_off.cqes+p.cq_entries*sizeof(struct io_uring_cqe);
    r->shared=!!(p.features&IORING_FEAT_SINGLE_MMAP);
    if(r->shared && r->cq_size>r->sq_size)r->sq_size=r->cq_size;
    r->sq=mmap(NULL,r->sq_size,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_POPULATE,r->fd,IORING_OFF_SQ_RING);
    if(r->sq==MAP_FAILED)goto fail;
    r->cq=r->shared?r->sq:mmap(NULL,r->cq_size,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_POPULATE,r->fd,IORING_OFF_CQ_RING);
    if(r->cq==MAP_FAILED)goto fail;
    r->sqe_size=p.sq_entries*sizeof(struct io_uring_sqe);
    r->sqes=mmap(NULL,r->sqe_size,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_POPULATE,r->fd,IORING_OFF_SQES);
    if(r->sqes==MAP_FAILED)goto fail;
    r->head=r->sq+p.sq_off.head;r->tail=r->sq+p.sq_off.tail;
    r->mask=r->sq+p.sq_off.ring_mask;r->array=r->sq+p.sq_off.array;
    r->cq_head=r->cq+p.cq_off.head;r->cq_tail=r->cq+p.cq_off.tail;
    r->cq_mask=r->cq+p.cq_off.ring_mask;r->cqes=r->cq+p.cq_off.cqes;
    int result=pthread_setspecific(key,r);if(result){errno=result;goto fail;}return r;
fail: {int e=errno;destroy(r);errno=e;return NULL;}
}

int kv_uring_readv(int fd,const struct kv_read *reads,unsigned n) {
    if(!n)return 0;
    if(n>64 || fd<0){errno=EINVAL;return -1;}
    for(unsigned i=0;i<n;i++)if(!reads[i].count || reads[i].count>64 || reads[i].expected>INT32_MAX){errno=EINVAL;return -1;}
    struct ring *r=get_ring();if(!r)return -1;
    unsigned initial=__atomic_load_n(r->head,__ATOMIC_ACQUIRE);
    if(initial!=__atomic_load_n(r->tail,__ATOMIC_ACQUIRE)){errno=EBUSY;return -1;}
    for(unsigned i=0;i<n;i++) {
        unsigned index=(initial+i)&*r->mask;struct io_uring_sqe *s=&r->sqes[index];memset(s,0,sizeof(*s));
        s->opcode=IORING_OP_READV;s->fd=fd;s->off=reads[i].offset;
        s->addr=(uintptr_t)reads[i].iov;s->len=reads[i].count;s->user_data=i;
        r->array[index]=index;
    }
    __atomic_store_n(r->tail,initial+n,__ATOMIC_RELEASE);
    unsigned submitted=0;int error=0;
    while(submitted<n) {
        int result=syscall(__NR_io_uring_enter,r->fd,n-submitted,0,0,NULL,0);
        submitted=__atomic_load_n(r->head,__ATOMIC_ACQUIRE)-initial;
        if(result<0 && errno!=EINTR){error=errno;break;}
    }
    unsigned completed=0;
    while(completed<submitted) {
        unsigned head=__atomic_load_n(r->cq_head,__ATOMIC_RELAXED);
        unsigned tail=__atomic_load_n(r->cq_tail,__ATOMIC_ACQUIRE);
        if(head==tail) {
            /* GETEVENTS drives task_work completions on kernels that defer them.
             * If enter fails unexpectedly, poll still waits for already issued I/O.
             */
            int result=syscall(__NR_io_uring_enter,r->fd,0,1,IORING_ENTER_GETEVENTS,NULL,0);
            if(result<0 && errno!=EINTR){
                if(!error)error=errno;
                struct pollfd p={.fd=r->fd,.events=POLLIN};while(poll(&p,1,100)<0 && errno==EINTR){}
            }
            continue;
        }
        while(head!=tail && completed<submitted) {
            struct io_uring_cqe c=r->cqes[head&*r->cq_mask];
            if(c.user_data>=n){if(!error)error=EIO;}
            else if(c.res<0){if(!error)error=-c.res;}
            else if((uint64_t)c.res!=reads[c.user_data].expected){if(!error)error=EIO;}
            ++completed;++head;
        }
        __atomic_store_n(r->cq_head,head,__ATOMIC_RELEASE);
    }
    if(error) {
        /* Cancel only SQEs never consumed by this non-SQPOLL ring. All issued
         * buffers have completed before the ring can be destroyed or reused. */
        __atomic_store_n(r->tail,__atomic_load_n(r->head,__ATOMIC_ACQUIRE),__ATOMIC_RELEASE);
        pthread_setspecific(key,NULL);destroy(r);errno=error;return -1;
    }
    return 0;
}
