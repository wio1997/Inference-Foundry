#include <acl/acl_prof.h>
#include <stdint.h>
#include <string.h>

int probe_profile_begin(const char *directory, aclprofConfig **config) {
    int status = aclprofInit(directory, strlen(directory));
    if (status != 0) {
        return status;
    }
    uint32_t device = 0;
    *config = aclprofCreateConfig(&device, 1, ACL_AICORE_NONE, NULL,
                                  ACL_PROF_ACL_API | ACL_PROF_TASK_TIME | ACL_PROF_HCCL_TRACE);
    if (*config == NULL) {
        aclprofFinalize();
        return -1;
    }
    status = aclprofStart(*config);
    if (status != 0) {
        aclprofDestroyConfig(*config);
        aclprofFinalize();
        *config = NULL;
    }
    return status;
}

int probe_profile_end(aclprofConfig *config) {
    int status = aclprofStop(config);
    if (status != 0) {
        return status;
    }
    status = aclprofDestroyConfig(config);
    if (status != 0) {
        return status;
    }
    return aclprofFinalize();
}
