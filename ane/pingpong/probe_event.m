// Is an MTLSharedEvent an IOSurfaceSharedEvent (the type e5rt accepts)? Prints the class chain and tries the bridges.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
int main(void) { @autoreleasepool {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  id<MTLSharedEvent> ev = [dev newSharedEvent];
  printf("MTLSharedEvent chain:");
  for (Class c = [(id)ev class]; c; c = class_getSuperclass(c)) printf(" %s", class_getName(c));
  printf("\n");
  Class S = NSClassFromString(@"IOSurfaceSharedEvent");
  printf("IOSurfaceSharedEvent class: %s\n", S ? "present" : "absent");
  if (S) {
    printf("  isKindOf: %d\n", (int)[(id)ev isKindOfClass:S]);
    unsigned n; Method *m = class_copyMethodList(S, &n); printf("  methods:");
    for (unsigned i = 0; i < n; i++) printf(" %s", sel_getName(method_getName(m[i]))); printf("\n"); free(m);
    m = class_copyMethodList(object_getClass(S), &n); printf("  class methods:");
    for (unsigned i = 0; i < n; i++) printf(" %s", sel_getName(method_getName(m[i]))); printf("\n"); free(m);
  }
  printf("MTLDevice responds newSharedEventWithMachPort: %d\n", (int)[dev respondsToSelector:NSSelectorFromString(@"newSharedEventWithMachPort:")]);
  printf("MTLSharedEvent responds eventPort: %d  newSharedEventHandle: %d\n",
         (int)[(id)ev respondsToSelector:NSSelectorFromString(@"eventPort")], (int)[(id)ev respondsToSelector:@selector(newSharedEventHandle)]);
  MTLSharedEventHandle *h = [ev newSharedEventHandle];
  printf("handle responds eventPort: %d\n", (int)[h respondsToSelector:NSSelectorFromString(@"eventPort")]);
}}
