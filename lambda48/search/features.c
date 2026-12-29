#define main original_main
#include "lambda-m.c"
#undef main
int main(){
    float out[47];
    while(fread(image,1,PIXELS,stdin)==PIXELS){
        features(image,out);
        fwrite(out,sizeof(*out),47,stdout);
    }
}
